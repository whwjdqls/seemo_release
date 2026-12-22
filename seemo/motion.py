"""Cosmos-3 Edge reasoner plus the original Phase-2 T2M/TI2M expert."""

from __future__ import annotations

import torch
from torch import nn

from . import config
from .layer import EdgeTextMotionLayer, _fresh_norm_like
from .motion_heads import MotionHeads
from .self_cross import EdgeSelfCrossMotionLayer


def _motion_positions(num_frames: int, text_length: int, device: torch.device) -> torch.Tensor:
    """Build the same shape-token + T x 1 x 1 mRoPE layout as Nano Phase 2."""

    from cosmos_framework.data.generator.sequence_packing.mrope import (
        get_3d_mrope_ids_vae_tokens,
    )

    shape_t = max(0, int(text_length) - 1)
    shape = torch.tensor([[shape_t], [text_length], [text_length]], dtype=torch.long, device=device)
    frame, _ = get_3d_mrope_ids_vae_tokens(
        grid_t=num_frames,
        grid_h=1,
        grid_w=1,
        temporal_offset=text_length,
        reset_spatial_indices=True,
        fps=None,
        temporal_compression_factor=1,
        base_temporal_compression_factor=4,
        start_frame_offset=0,
    )
    return torch.cat((shape, frame.to(device=device, dtype=torch.long)), dim=1)


class EdgePhase2MotionExpert(nn.Module):
    """Frozen Edge multimodal reasoner with a fresh Nano-style motion pathway.

    The motion pathway preserves the original Phase-2 topology.  Its residual
    width and Q/K/V head geometry are set by Edge because those tensors enter a
    shared attention operation with reasoner tokens.
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        frozen_edge,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.compute_dtype = dtype

        self.attention_mode = config.MOTION_ATTENTION_MODE
        # Phase 3 supplies the same frozen reasoner with its native generator
        # retained. The default Phase-2 construction and state keys are unchanged.
        edge = frozen_edge
        # Keep the 2B frozen reasoner outside this module's registered parameter
        # tree.  The per-layer wrappers hold non-registering references too, so
        # DDP synchronizes and checkpoints only the motion expert.
        object.__setattr__(self, "backbone", edge.backbone)
        object.__setattr__(self, "_edge", edge)

        geometry = edge.geometry
        self.motion_layer_indices = tuple(config.MOTION_LAYER_INDICES)
        motion_set = set(self.motion_layer_indices)
        layer_type = (
            EdgeTextMotionLayer if self.attention_mode == "joint" else EdgeSelfCrossMotionLayer
        )
        self.layers = nn.ModuleList(
            [
                layer_type(
                    base_layer=base_layer,
                    hidden_size=geometry.hidden_size,
                    num_heads=geometry.num_attention_heads,
                    num_kv_heads=geometry.num_key_value_heads,
                    head_dim=geometry.head_dim,
                    motion_intermediate_size=config.MOTION_INTERMEDIATE_SIZE,
                    has_motion=index in motion_set,
                )
                for index, base_layer in enumerate(self.backbone.layers)
            ]
        )
        self.heads = MotionHeads(geometry.hidden_size, motion_dim=config.MOTION_DIM)
        self.norm_moe_motion = _fresh_norm_like(self.backbone.norm, geometry.hidden_size)
        self.layers.to(device=self.device, dtype=dtype)
        # Only parameter storage changes. Edge RMSNorm performs its reduction
        # in FP32 and returns the incoming activation dtype, keeping the BF16
        # projections/packed attention compatible. AdamW follows param dtype.
        motion_norm_names = {
            "input_norm_motion",
            "post_norm_motion",
            "q_norm_motion",
            "k_norm_motion",
            "input_norm_cross_motion",
            "q_norm_cross_motion",
            "k_norm_cross_motion",
            "v_norm_cross_motion",
        }
        for name, module in self.layers.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if (
                config.MOTION_NORM_DTYPE == "float32"
                and leaf in motion_norm_names
                or config.REASONER_K_NORM_TRAINABLE
                and leaf == "reasoner_k_norm_motion"
                or config.REASONER_V_NORM_TRAINABLE
                and leaf == "reasoner_v_norm_motion"
            ):
                module.float()
        io_dtype = torch.float32 if config.MOTION_IO_DTYPE == "float32" else dtype
        # Do not round FP32-initialized I/O weights or the non-persistent time
        # frequencies through BF16 on the Nano-parity path.
        self.heads.to(device=self.device, dtype=io_dtype)
        self.heads.time_embedder.to(device=self.device, dtype=torch.float32)
        self.norm_moe_motion.to(device=self.device, dtype=io_dtype)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        self._edge.visual.eval()
        return self

    def prepare_conditions(self, captions):
        return [self._edge.encode_text(caption) for caption in captions]

    def motion_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only the fresh motion pathway, never the frozen Edge base."""

        state = self.state_dict()
        return {name: value for name, value in state.items() if not name.startswith("backbone.")}

    def load_motion_state_dict(
        self, state: dict[str, torch.Tensor], *, strict: bool = True
    ) -> None:
        expected = set(self.motion_state_dict())
        supplied = set(state)
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"motion checkpoint key mismatch: missing={missing[:12]} "
                f"unexpected={unexpected[:12]}"
            )
        incompatible = self.load_state_dict(state, strict=False)
        bad_missing = [key for key in incompatible.missing_keys if not key.startswith("backbone.")]
        if strict and (bad_missing or incompatible.unexpected_keys):
            raise RuntimeError(
                f"motion checkpoint load mismatch: missing={bad_missing[:12]} "
                f"unexpected={incompatible.unexpected_keys[:12]}"
            )
