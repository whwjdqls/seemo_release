"""Two-role Edge attention: causal reasoner plus full motion queries."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from cosmos_framework.model.attention import attention as attention_kernel
from cosmos_framework.model.attention.masks import CausalType
from torch import Tensor


@dataclass(frozen=True)
class PackedLayout:
    text_idx: Tensor
    motion_idx: Tensor
    text_offsets: Tensor
    motion_offsets: Tensor
    sample_offsets: Tensor
    max_text_len: int
    max_motion_len: int
    max_sample_len: int


def _offsets(lengths: list[int], device: torch.device | str) -> Tensor:
    values = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    return torch.tensor(values, dtype=torch.int32, device=device)


def build_layout(
    text_lengths: list[int],
    motion_lengths: list[int],
    device: torch.device | str,
) -> PackedLayout:
    if len(text_lengths) != len(motion_lengths) or not text_lengths:
        raise ValueError("text_lengths and motion_lengths must be non-empty and have equal length")
    text_parts, motion_parts = [], []
    sample_lengths = []
    cursor = 0
    for nt, nm in zip(text_lengths, motion_lengths, strict=True):
        if nt <= 0 or nm <= 0:
            raise ValueError(f"each sample needs text and motion tokens, got text={nt} motion={nm}")
        text_parts.append(torch.arange(cursor, cursor + nt, device=device, dtype=torch.long))
        motion_parts.append(
            torch.arange(cursor + nt, cursor + nt + nm, device=device, dtype=torch.long)
        )
        sample_lengths.append(nt + nm)
        cursor += nt + nm
    return PackedLayout(
        text_idx=torch.cat(text_parts),
        motion_idx=torch.cat(motion_parts),
        text_offsets=_offsets(text_lengths, device),
        motion_offsets=_offsets(motion_lengths, device),
        sample_offsets=_offsets(sample_lengths, device),
        max_text_len=max(text_lengths),
        max_motion_len=max(motion_lengths),
        max_sample_len=max(sample_lengths),
    )


def motion_self_attention(q: Tensor, k: Tensor, v: Tensor, layout: PackedLayout) -> Tensor:
    """Bidirectional attention over shape + valid motion tokens, never text."""
    return (
        attention_kernel(
            q[None],
            k[None],
            v[None],
            cumulative_seqlen_Q=layout.motion_offsets,
            cumulative_seqlen_KV=layout.motion_offsets,
            max_seqlen_Q=layout.max_motion_len,
            max_seqlen_KV=layout.max_motion_len,
            is_causal=False,
        )
        .squeeze(0)
        .flatten(-2, -1)
    )


def reasoner_causal_attention(q: Tensor, k: Tensor, v: Tensor, layout: PackedLayout) -> Tensor:
    if layout.max_text_len == 1:
        # Every packed reasoner sequence contains exactly one token. Its
        # causal softmax is [1], so attention is V with the normal GQA head
        # repetition. NATTEN's CUTLASS configuration rejects max_seqlen=1,
        # even in inference; do not change the caption-only CFG prompt to
        # work around that backend restriction.
        query_heads, value_heads = q.shape[-2], v.shape[-2]
        if query_heads % value_heads:
            raise ValueError("reasoner query heads must be divisible by value heads")
        return v.repeat_interleave(query_heads // value_heads, dim=-2).flatten(-2, -1)
    return (
        attention_kernel(
            q[None],
            k[None],
            v[None],
            cumulative_seqlen_Q=layout.text_offsets,
            cumulative_seqlen_KV=layout.text_offsets,
            max_seqlen_Q=layout.max_text_len,
            max_seqlen_KV=layout.max_text_len,
            is_causal=True,
            causal_type=CausalType.DontCare,
        )
        .squeeze(0)
        .flatten(-2, -1)
    )


__all__ = [
    "PackedLayout",
    "build_layout",
    "motion_self_attention",
    "reasoner_causal_attention",
]
