from __future__ import annotations

from typing import Iterable, List

import plotly.express as px
import streamlit as st
import torch
from torch import Tensor


def _compute_token_importance(
    attn_per_layer: Iterable[Tensor],
    target_position: int = 0,
) -> Tensor:
    """Aggregate attention into a simple token-importance score.

    This approximates token importance by aggregating attention from a
    chosen query position (e.g. [CLS]) across layers and heads.
    """

    importance: Tensor | None = None
    for attn in attn_per_layer:
        # Expected shape: (batch, heads, seq_len, seq_len)
        if attn is None or attn.ndim != 4 or attn.size(0) == 0:
            continue
        # Average heads for the chosen query position and sum across layers.
        layer_contrib = attn[0, :, target_position, :].mean(dim=0)
        importance = layer_contrib if importance is None else importance + layer_contrib

    if importance is None:
        return torch.zeros(0)

    # Normalize to [0, 1] for easier visualization.
    importance = importance.clamp(min=0)
    max_val = float(importance.max().item()) if importance.numel() > 0 else 0.0
    if max_val > 0:
        importance = importance / max_val
    return importance


def render_token_attribution(
    tokens: List[str],
    attn_per_layer: Iterable[Tensor],
    target_position: int = 0,
) -> None:
    """Display token attribution scores as a bar chart."""

    if not tokens:
        st.write("No tokens available for attribution.")
        return

    importance = _compute_token_importance(attn_per_layer, target_position=target_position)
    if importance.numel() == 0:
        st.write("No attention weights available for attribution.")
        return

    # Align importance length with tokens (trim or pad with zeros).
    scores = importance.detach().cpu().tolist()
    if len(scores) < len(tokens):
        scores = scores + [0.0] * (len(tokens) - len(scores))
    scores = scores[: len(tokens)]

    data = {"token": tokens, "importance": scores}

    st.subheader("Token attribution (approximate)")
    fig = px.bar(
        data,
        x="token",
        y="importance",
        labels={"token": "Token", "importance": "Importance"},
    )
    st.plotly_chart(fig, use_container_width=True)

