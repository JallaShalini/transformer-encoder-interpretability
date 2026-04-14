"""Metrics utilities for attention-based analysis."""

from __future__ import annotations

from typing import Iterable, List

import torch
from torch import Tensor


def attention_entropy(attn_weights: Tensor) -> Tensor:
    """Compute entropy of attention distributions.

    Args:
        attn_weights: Tensor of shape (batch, heads, seq_len, seq_len).

    Returns:
        Tensor of shape (batch, heads, seq_len) with entropy for each query
        position over keys.
    """

    p = attn_weights + 1e-12
    entropy = -torch.sum(p * torch.log(p), dim=-1)
    return entropy


def mean_head_entropy_per_layer(attn_per_layer: Iterable[Tensor]) -> Tensor:
    """Aggregate attention entropy per layer and head.

    Args:
        attn_per_layer: iterable of attention tensors, one per layer, each of
            shape (batch, heads, seq_len, seq_len).

    Returns:
        Tensor of shape (num_layers, num_heads) where each entry is the mean
        entropy for that (layer, head), averaged over batch and query tokens.
    """

    entropies: List[Tensor] = []
    for attn in attn_per_layer:
        ent = attention_entropy(attn)  # (batch, heads, seq_len)
        ent_mean = ent.mean(dim=(0, 2))  # (heads,)
        entropies.append(ent_mean)

    return torch.stack(entropies, dim=0)


def compute_attention_entropy(attn_weights: Tensor) -> Tensor:
    """Backward-compatible alias for attention_entropy."""

    return attention_entropy(attn_weights)

