"""Full frozen Edge loader and native generator packing, with no framework patches."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .config import ASSETS, RECIPE, sha256


@dataclass(frozen=True)
class EdgeGeometry:
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int


class FrozenEdgeReasoner:
    def tokenize_text(self, text: str | None) -> torch.LongTensor:
        """Select the checkpoint's T2M packing without changing TI2M packing.

        Nano's historical motion-only path uses raw caption IDs, or one EOS
        for empty/whitespace-only CFG input. Keep Edge's own tokenizer and
        vocabulary; only the surrounding generation tokens are ablated.
        """
        text = "" if text is None else str(text)
        ids = (
            list(self.tokenizer(text, add_special_tokens=False).get("input_ids", []))
            if text.strip()
            else []
        )
        if not ids:
            ids = [self.special_tokens["eos_token_id"]]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def encode_text(self, text: str | None) -> dict[str, torch.Tensor | int]:
        ids = self.tokenize_text(text)
        embeds = self.backbone.embed_tokens(ids).to(self.dtype)
        length = int(ids.numel())
        positions = torch.arange(length, device=self.device, dtype=torch.long)
        return {
            "input_ids": ids.detach(),
            "inputs_embeds": embeds.detach(),
            "position_ids": positions.unsqueeze(0).expand(3, -1).detach(),
            "next_position_id": length,
        }

    def rope(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(self.device)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(1)
        dummy = torch.empty(0, device=self.device, dtype=self.dtype)
        cos, sin = self.backbone.rotary_emb(dummy, position_ids=position_ids)
        return cos.squeeze(0).to(self.dtype), sin.squeeze(0).to(self.dtype)


def dcp_directory(path):
    path = Path(path)
    if (path / "model/.metadata").is_file():
        return path / "model"
    if (path / ".metadata").is_file():
        return path
    raise FileNotFoundError(f"No DCP metadata under {path}")


def phase1_delta_prefixes(contract):
    mode = contract.get("adaptation_mode", "global_lora")
    if mode not in {"global_lora", "global_lora_video_io"}:
        raise ValueError(f"Unsupported frozen Phase-1 adaptation mode: {mode}")
    prefixes = ("action2llm.", "llm2action.", "action_modality_embed")
    if mode == "global_lora_video_io":
        prefixes += ("vae2llm.", "llm2vae.")
    return prefixes


def load_selected_dcp(net, path, prefix, select):
    from torch.distributed.checkpoint import FileSystemReader, load_state_dict

    reader = FileSystemReader(str(dcp_directory(path)))
    metadata = reader.read_metadata().state_dict_metadata
    destination = net.state_dict()
    selected = {}
    for name, tensor in destination.items():
        if not select(name):
            continue
        key = prefix + name
        if key not in metadata or tuple(metadata[key].size) != tuple(tensor.shape):
            raise RuntimeError(f"Missing or incompatible specialist tensor: {key}")
        selected[key] = tensor
    if not selected:
        raise RuntimeError(f"Empty checkpoint selection from {path}")
    load_state_dict(selected, storage_reader=reader, no_dist=True)
    print(f"[phase3/load] {path}: {len(selected)} tensors ({prefix})", flush=True)
    return sorted(selected)


class FullFrozenEdge(FrozenEdgeReasoner):
    """Reuse Phase-2 text/RoPE methods but retain native video generation."""

    def __init__(self, phase1, phase2, device, edge_root, base_dcp, motion_contract):
        from cosmos_framework.configs.base.experiment.sft.models.edge_model_config import (
            EDGE_MODEL_CONFIG,
        )
        from cosmos_framework.data.generator.processors import build_processor
        from cosmos_framework.data.generator.sequence_packing.modality import add_special_tokens
        from cosmos_framework.model.generator.mot.cosmos3_vfm_network import (
            Cosmos3VFMNetwork,
            Cosmos3VFMNetworkConfig,
        )
        from cosmos_framework.utils.generator.lora import inject_lora_pre_fsdp
        from cosmos_framework.utils.lazy_config import instantiate

        self.device, self.dtype, self.verbose = torch.device(device), torch.bfloat16, True
        self.motion_contract = motion_contract
        expected = {
            "model_family": "cosmos3_edge_nemotron_2b_dense_vl",
            "hidden_size": 2048,
            "num_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "motion_dim": 283,
            "motion_intermediate_size": 3072,
            "motion_layer_indices": RECIPE["bridge_layers"],
            "motion_attention_mode": "self_cross_final_hidden",
            "cross_attention_key_normalization": "rmsnorm",
            "cross_attention_value_normalization": "none",
            "cross_attention_reasoner_rope": True,
            "text_packing": "nano_caption_only",
            "motion_io_dtype": "float32",
            "motion_norm_dtype": "bfloat16",
            "motion_self_attention_per_gap": 0,
            "motion_self_attention_before_joint": False,
            "reasoner_k_norm_bypass": True,
            "reasoner_k_norm_trainable": False,
            "reasoner_v_norm_trainable": False,
            "reasoner_kv_projection": "none",
            "motion_representation": "camera_head_recanonicalization_v1",
        }
        for key, value in expected.items():
            if self.motion_contract.get(key, False if isinstance(value, bool) else None) != value:
                raise RuntimeError(
                    f"Wrong phase-2 contract {key}: {self.motion_contract.get(key)!r} != {value!r}"
                )
        for key, path in (("motion_mean", ASSETS / "mean.npy"), ("motion_std", ASSETS / "std.npy")):
            if sha256(path) != self.motion_contract[key]:
                raise RuntimeError(f"Phase-2 normalization mismatch: {key}")
        if (
            sha256(edge_root / "model.safetensors.index.json")
            != self.motion_contract["edge_model_index"]
        ):
            raise ValueError("Wrong Cosmos3-Edge model index")
        base = dcp_directory(base_dcp)
        metadata_hash = sha256(base / ".metadata")
        if metadata_hash != self.motion_contract["edge_dcp_metadata"]:
            # Recreating DCP changes its save ID. Match the conversion record
            # against both the original model index and the local metadata.
            record = base.parent / "seemo_conversion.json"
            if not record.exists() or json.loads(record.read_text()) != {
                "edge_model_index": self.motion_contract["edge_model_index"],
                "edge_dcp_metadata": metadata_hash,
            }:
                raise RuntimeError(
                    "Unexpected Edge DCP. Rebuild with python -m seemo.convert_edge."
                )

        contract = {"adaptation_mode": phase1["adaptation_mode"]}
        saved = phase1["config"]
        rf = saved["rectified_flow_training_config"]
        if (
            float(rf["loss_scale"]) != 10
            or rf["normalize_loss_by_active"]
            or rf.get("sample_level_loss_averaging", False)
            or rf["train_time_weight"] != "uniform"
        ):
            raise RuntimeError("Phase-1 video objective differs from the approved phase-3 recipe")
        if saved["lora_rank"] != 16 or saved["lora_alpha"] != 32:
            raise RuntimeError("Unexpected phase-1 LoRA geometry")
        diffusion = saved["diffusion_expert_config"]
        cfg = copy.deepcopy(EDGE_MODEL_CONFIG)
        # The framework stores this path relative to its source checkout.
        import cosmos_framework

        location = Path(cosmos_framework.__file__).resolve().parent.parent
        language_config = cfg["vlm_config"]["model_instance"]["config"]["base_config"]
        language_config["json_file"] = str(location / language_config["json_file"])
        with torch.device("meta"):
            language = instantiate(cfg["vlm_config"]["model_instance"])
            nc = Cosmos3VFMNetworkConfig(
                vlm_config=language.config,
                latent_patch_size=2,
                latent_downsample_factor=16,
                latent_channel_size=48,
                max_latent_h=20,
                max_latent_w=20,
                max_latent_t=saved["state_t"],
                enable_fps_modulation=True,
                enable_vision_modality_embeddings=diffusion["enable_vision_modality_embeddings"],
                enable_media_modality_embedding=diffusion["enable_media_modality_embedding"],
                enable_action_modality_embedding=diffusion["enable_action_modality_embedding"],
                base_fps=24,
                vision_gen=True,
                action_gen=True,
                sound_gen=False,
                joint_attn_implementation="two_way",
                timestep_scale=0.001,
                action_dim=64,
                num_embodiment_domains=32,
                action_io_projector_type=saved["action_io_projector_type"],
                temporal_compression_factor_vision=4,
                video_temporal_causal=False,
                enable_input_bias=saved["enable_input_bias"],
            )
            nc._attn_implementation_internal = "eager"
            net = Cosmos3VFMNetwork(language_model=language, config=nc)
            inject_lora_pre_fsdp(
                net, lora_rank=16, lora_alpha=32, lora_target_modules=saved["lora_target_modules"]
            )
        net.to(dtype=self.dtype).to_empty(device=self.device)
        net.language_model.model.rotary_emb.init_weights(buffer_device=self.device)
        net.time_embedder.float()
        net.time_embedder._init_weights(buffer_device=self.device)
        base_keys = load_selected_dcp(net, base, "net.", lambda name: "lora_" not in name)
        delta_prefixes = phase1_delta_prefixes(contract)

        def select_delta(name):
            return "lora_" in name or name.startswith(delta_prefixes)

        delta_keys = []
        with torch.no_grad():
            for name, tensor in net.state_dict().items():
                if select_delta(name):
                    key = "net_ema." + name
                    value = phase1["state"][key]
                    if value.shape != tensor.shape:
                        raise ValueError(f"Incompatible video tensor {key}")
                    tensor.copy_(value)
                    delta_keys.append(key)
        if sum("lora_" in name for name in delta_keys) != 224:
            raise RuntimeError("Expected all 224 phase-1 EMA LoRA tensors")
        video_keys = {
            "net_ema." + name
            for name in ("vae2llm.weight", "vae2llm.bias", "llm2vae.weight", "llm2vae.bias")
        }
        if contract.get("adaptation_mode") == "global_lora_video_io" and not video_keys <= set(
            delta_keys
        ):
            raise RuntimeError("Missing trained Phase-1 EMA video input/output projections")
        net.eval().requires_grad_(False)
        self.net, self.backbone = net, net.language_model.model
        self.geometry = EdgeGeometry(2048, 28, 16, 8, 128)
        self.config = getattr(language.config, "text_config", language.config)
        self.visual = nn.Identity().eval()  # These two tasks have no SigLIP image branch.
        self.multimodal_lm = SimpleNamespace(
            model=self.backbone, visual=self.visual, config=language.config
        )
        self.processor = build_processor(str(edge_root))
        self.tokenizer, special = add_special_tokens(self.processor.tokenizer)
        special["eos_token_id"] = int(self.tokenizer.eos_token_id)
        if self.tokenizer.bos_token_id is not None:
            special["bos_token_id"] = int(self.tokenizer.bos_token_id)
        self.special_tokens = {key: int(value) for key, value in special.items()}
        self.provenance = {
            "phase1_ema": True,
            "phase1_metadata_sha256": phase1["source_metadata"],
            "phase1_contract": contract,
            "base_tensors": len(base_keys),
            "phase1_delta_tensors": len(delta_keys),
            "phase2": str(phase2),
            "phase2_contract": self.motion_contract,
            "phase1_video_projection_tensors": sorted(video_keys & set(delta_keys)),
        }

    def pack_video(self, captions, modes, latents, sigma):
        from cosmos_framework.data.generator.augmentors.duration_fps_text_timestamps import (
            DEFAULT_TEMPLATE,
        )
        from cosmos_framework.data.generator.augmentors.resolution_text_info import (
            DEFAULT_VIDEO_TEMPLATE,
        )
        from cosmos_framework.data.generator.sequence_packing import pack_input_sequence
        from cosmos_framework.data.generator.sequence_packing.sequence import SequencePlan
        from cosmos_framework.model.generator.utils.data_and_condition import GenerationDataClean

        text, plans = [], []
        for caption, mode in zip(captions, modes, strict=True):
            if mode == "video2motion":
                caption, clean = "", list(range(25))
            elif mode in {"motimg2video", "joint"}:
                # Preserve the original blank-caption prefix, including punctuation.
                duration = DEFAULT_TEMPLATE.format(duration=97 / 20, fps=20.0)
                caption = (
                    ". "
                    + duration.rstrip(".")
                    + ". "
                    + DEFAULT_VIDEO_TEMPLATE.format(height=256, width=256)
                )
                clean = [0]
            else:
                raise ValueError(mode)
            text.append(list(self.tokenizer(caption, add_special_tokens=False)["input_ids"]))
            plans.append(
                SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=clean)
            )
        data = GenerationDataClean(
            batch_size=len(modes),
            is_image_batch=False,
            x0_tokens_vision=list(latents),
            fps_vision=torch.full((len(modes),), 20.0),
        )
        packed = pack_input_sequence(
            sequence_plans=plans,
            input_text_indexes=text,
            gen_data_clean=data,
            input_timesteps=sigma.detach().float().cpu() * 1000.0,
            special_tokens=self.special_tokens,
            latent_patch_size=2,
            include_end_of_generation_token=False,
            unified_3d_mrope_reset_spatial_ids=True,
            unified_3d_mrope_temporal_modality_margin=15000,
            enable_fps_modulation=True,
            base_fps=24.0,
            temporal_compression_factor=4,
            vision_temporal_position_mode="latent_index",
            action_dim=64,
        )
        packed.to_cuda()
        return packed
