"""Interleave the native Edge generator, frozen motion blocks and seven bridges."""

from __future__ import annotations

import torch
from torch import nn

from .attention import build_layout
from .bridge import BridgeMeta, LocalModalityBridge
from .config import RECIPE
from .motion import EdgePhase2MotionExpert, _motion_positions
from .native import FullFrozenEdge
from .self_cross import encode_reasoner_memory


def bridge_meta(mode, device):
    frames = torch.arange(25, device=device).repeat_interleave(64)
    motion_frames = torch.arange(-1, 97, device=device)
    return BridgeMeta(
        mode=mode,
        gen_frame=frames,
        gen_clean=torch.ones_like(frames, dtype=torch.bool)
        if mode == "video2motion"
        else frames == 0,
        motion_frame=motion_frames,
        motion_clean=motion_frames < 0
        if mode != "motimg2video"
        else torch.ones_like(motion_frames, dtype=torch.bool),
        gen_source_start=torch.where(frames == 0, frames, 4 * frames - 3),
        gen_source_end=4 * frames,
    )


class SeeMo(nn.Module):
    def __init__(self, phase1, phase2, edge_root, base_dcp, payload, device="cuda"):
        super().__init__()
        edge = FullFrozenEdge(phase1, phase2, device, edge_root, base_dcp, payload["contract"])
        object.__setattr__(self, "edge", edge)
        object.__setattr__(self, "native", edge.net)
        self.motion = EdgePhase2MotionExpert(device=device, frozen_edge=edge)
        if int(payload["step"]) != 200000:
            raise RuntimeError("This recipe requires the selected phase-2 200k checkpoint")
        saved_args = payload["args"]
        for name, weight in RECIPE["motion_weights"].items():
            if float(saved_args[name]) != weight:
                raise RuntimeError(f"Source phase-2 loss mismatch: {name}")
        if saved_args.get("joint_loss_mode", "centered") != "centered":
            raise RuntimeError("Expected the centered decoded-joint specialist")
        self.motion.load_motion_state_dict(payload["motion_state"], strict=True)
        self.motion.requires_grad_(False).eval()
        self.bridges = nn.ModuleDict(
            {
                str(index): LocalModalityBridge(
                    2048,
                    16,
                    128,
                    conditioning_attention=RECIPE.get("conditioning_attention", "directional"),
                    parameterization=RECIPE.get("bridge_parameterization", "shared"),
                ).to(device=device, dtype=torch.float32)
                for index in RECIPE["bridge_layers"]
            }
        )
        self.provenance = edge.provenance

    def train(self, mode=True):
        super().train(mode)
        self.motion.eval()
        self.native.eval()
        return self

    def prepare_motion(self, motion, neutral, sigma, captions, modes):
        device, batch = motion.device, len(captions)
        condition = self.motion.prepare_conditions(captions)
        noisy = torch.tensor([mode != "motimg2video" for mode in modes], device=device)[
            :, None
        ].expand(batch, 97)
        shape = self.motion.heads.encode_shape(neutral)
        # Clean M2V motion has sigma=0. Adding E_M(0) is separate from its
        # clean/target role in the bridge mask and does not affect V2M sigma.
        embedding_mask = noisy
        if RECIPE.get("clean_motion_timestep", "omit") == "zero":
            clean_samples = torch.tensor([mode == "motimg2video" for mode in modes], device=device)
            if (sigma[clean_samples] != 0).any():
                raise ValueError("Clean M2V motion must use sigma zero")
            embedding_mask = torch.ones_like(noisy)
        frames = self.motion.heads.encode_motion(motion, sigma, embedding_mask)
        parts, positions, lengths = [], [], []
        for i, text in enumerate(condition):
            emb = text["inputs_embeds"].to(torch.bfloat16)
            parts.extend((emb, torch.cat((shape[i], frames[i])).to(torch.bfloat16)))
            positions.extend(
                (text["position_ids"], _motion_positions(97, int(text["next_position_id"]), device))
            )
            lengths.append(len(emb))
        packed = torch.cat(parts)
        layout = build_layout(lengths, [98] * batch, device)
        cos, sin = self.edge.rope(torch.cat(positions, dim=1))
        _, memory = encode_reasoner_memory(
            self.motion.layers,
            packed,
            layout,
            cos,
            sin,
            self.motion.backbone.norm,
            "self_cross_final_hidden",
        )
        return (
            packed.index_select(0, layout.motion_idx),
            memory,
            layout,
            cos.index_select(0, layout.motion_idx),
            sin.index_select(0, layout.motion_idx),
            cos.index_select(0, layout.text_idx),
            sin.index_select(0, layout.text_idx),
        )

    def forward(
        self,
        *,
        motion,
        neutral,
        video,
        motion_sigma,
        video_sigma,
        captions,
        modes,
        bridges_enabled=True,
    ):
        from cosmos_framework.data.generator.sequence_packing.runtime import (
            from_all_seq,
            from_und_gen_splits,
            get_all_seq,
            get_gen_seq,
            get_und_seq,
        )
        from cosmos_framework.model.generator.mot.attention import build_packed_sequence

        if tuple(motion.shape[1:]) != (97, 283) or tuple(video.shape[1:]) != (48, 25, 16, 16):
            raise ValueError("Phase-3 requires T97 motion and [48,25,16,16] cached latents")
        batch = motion.shape[0]
        if len(modes) != batch or set(modes) - set(RECIPE["tasks"]):
            raise ValueError("Unsupported phase-3 task batch")
        motion_state, memory, layout, mc, ms, tc, ts = self.prepare_motion(
            motion, neutral, motion_sigma, captions, modes
        )
        packed = self.edge.pack_video(
            [""] * batch, modes, [v.unsqueeze(0) for v in video], video_sigma
        )
        sequence, dtype = self.native._encode_text(packed)
        shapes = self.native._encode_vision(packed, sequence, dtype)
        state, attention, _ = build_packed_sequence(
            "two_way",
            packed_sequence=sequence,
            attn_modes=packed.attn_modes,
            split_lens=packed.split_lens,
            sample_lens=packed.sample_lens,
            packed_und_token_indexes=packed.text_indexes,
            packed_gen_token_indexes=packed.vision.sequence_indexes,
            num_heads=16,
            is_image_batch=False,
            head_dim=128,
            num_layers=28,
            token_shapes=packed.vision.token_shapes,
            natten_parameter_list=None,
            cp_world_size=1,
            video_temporal_causal=False,
            vision_token_shapes=packed.vision.token_shapes,
            action_token_shapes=None,
            num_action_tokens_per_supertoken=0,
            null_action_supertokens=False,
            pad_for_cuda_graphs=False,
            prepared_metadata=packed.get_sequence_pack_metadata(),
        )
        # Native generator positions remain floating point for FPS modulation.
        cos, sin = self.native.language_model.model.rotary_emb(
            get_gen_seq(state), position_ids=packed.position_ids.unsqueeze(1)
        )
        native_rope = (from_all_seq(cos.squeeze(0), state), from_all_seq(sin.squeeze(0), state))
        metadata = [bridge_meta(mode, motion.device) for mode in modes]

        for index, native_layer in enumerate(self.native.language_model.model.layers):
            state, _, _ = native_layer(state, attention, native_rope)
            und, gen = get_und_seq(state), get_gen_seq(state)
            state = from_und_gen_splits(und, gen, state)
            if str(index) not in self.bridges:
                continue
            layer = self.motion.layers[index]
            motion_state = layer.forward_motion(motion_state, memory, layout, mc, ms, tc, ts)
            if bridges_enabled:
                bridge = self.bridges[str(index)]

                def bridge_step(gen_value, motion_value, block=bridge):
                    gen_parts, motion_parts = [], []
                    for sample, meta in enumerate(metadata):
                        g, m = block(
                            gen_value[sample * 1600 : (sample + 1) * 1600],
                            motion_value[sample * 98 : (sample + 1) * 98],
                            meta,
                        )
                        gen_parts.append(g)
                        motion_parts.append(m)
                    # Preserve any packer-owned padding, never bridge samples together.
                    gen_parts.append(gen_value[batch * 1600 :])
                    return torch.cat(gen_parts), torch.cat(motion_parts)

                gen, motion_state = bridge_step(gen, motion_state)
                state = from_und_gen_splits(und, gen, state)

        backbone = self.native.language_model.model
        state = from_und_gen_splits(
            backbone.norm(get_und_seq(state)), backbone.norm_moe_gen(get_gen_seq(state)), state
        )
        output = {}
        self.native._decode_vision(packed, get_all_seq(state), output, shapes)
        motion_hidden = self.motion.norm_moe_motion(motion_state).reshape(batch, 98, 2048)
        # Preserve the specialist's per-sequence FP32 projection shape. A
        # batched GEMM changes accumulation order despite identical inputs,
        # breaking bit-exact zero-bridge parity with Phase 2.
        output["motion"] = torch.stack(
            [self.motion.heads.decode(rows[1:]) for rows in motion_hidden]
        )
        output["video"] = torch.stack(
            [item.reshape(48, 25, 16, 16) for item in output["preds_vision"]]
        )
        return output
