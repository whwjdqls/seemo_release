"""One frozen Edge reasoner layer with an optional trainable motion pathway."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn


def _fresh_norm_like(reference: nn.Module, width: int) -> nn.Module:
    eps = getattr(reference, "variance_epsilon", getattr(reference, "eps", 1e-5))
    if isinstance(reference, nn.Identity):
        return nn.Identity()
    try:
        return type(reference)(width, eps=eps)
    except TypeError:
        return type(reference)(width)


def _run_mlp(module: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    output = module(hidden)
    return output[0] if isinstance(output, tuple) else output


class EdgeMotionMLP(nn.Module):
    """Original Phase-2 motion FFN: fresh three-linear SwiGLU.

    This deliberately follows the Nano motion expert instead of cloning the
    Edge reasoner FFN.  Shared attention constrains the residual and projected
    head geometry, not the private motion FFN activation or topology.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, *, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden))


class EdgeTextMotionLayer(nn.Module):
    def __init__(
        self,
        base_layer: nn.Module,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        motion_intermediate_size: int,
        has_motion: bool,
    ) -> None:
        super().__init__()
        attention = base_layer.self_attn
        if attention.k_norm_und_for_gen is None:
            raise ValueError("Edge text-motion attention requires k_norm_und_for_gen")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.has_motion = bool(has_motion)
        self._apply_rotary = attention._apply_rotary_pos_emb
        frozen = SimpleNamespace(
            input_norm=base_layer.input_layernorm,
            post_norm=base_layer.post_attention_layernorm,
            q_proj=attention.q_proj,
            k_proj=attention.k_proj,
            v_proj=attention.v_proj,
            o_proj=attention.o_proj,
            q_norm=attention.q_norm,
            k_norm=attention.k_norm,
            k_norm_for_motion=attention.k_norm_und_for_gen,
            mlp=base_layer.mlp,
        )
        object.__setattr__(self, "_frozen", frozen)

        if has_motion:
            bias = attention.q_proj.bias is not None
            self.input_norm_motion = _fresh_norm_like(base_layer.input_layernorm, hidden_size)
            self.post_norm_motion = _fresh_norm_like(
                base_layer.post_attention_layernorm, hidden_size
            )
            self.q_proj_motion = nn.Linear(hidden_size, num_heads * head_dim, bias=bias)
            self.k_proj_motion = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
            self.v_proj_motion = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
            self.o_proj_motion = nn.Linear(num_heads * head_dim, hidden_size, bias=bias)
            self.q_norm_motion = _fresh_norm_like(attention.k_norm_und_for_gen, head_dim)
            self.k_norm_motion = _fresh_norm_like(attention.k_norm_und_for_gen, head_dim)
            self.mlp_motion = EdgeMotionMLP(
                hidden_size, motion_intermediate_size, bias=base_layer.mlp.up_proj.bias is not None
            )
            self.reset_motion_parameters()

    @torch.no_grad()
    def reset_motion_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _rotary(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._apply_rotary(q, k, cos, sin, unsqueeze_dim=1)
