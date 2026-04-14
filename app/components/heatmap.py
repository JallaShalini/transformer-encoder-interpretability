from __future__ import annotations

from typing import List

import numpy as np
import plotly.express as px
import streamlit as st


def render_attention_heatmap(
    layer: int,
    head: int,
    tokens: List[str],
    attn_matrix,
) -> None:
    """Render an attention heatmap for a single layer/head.

    Args:
        layer: Selected encoder layer index.
        head: Selected head index within the layer.
        tokens: List of tokens corresponding to sequence positions.
        attn_matrix: 2D attention array of shape (seq_len, seq_len).
    """

    if attn_matrix is None:
        st.write("No attention weights available for this selection.")
        return

    attn = np.asarray(attn_matrix)
    if attn.ndim != 2:
        st.write("Expected a 2D attention matrix for heatmap.")
        return

    seq_len = min(len(tokens), attn.shape[0], attn.shape[1])
    if seq_len == 0:
        st.write("No tokens to display.")
        return

    tokens_trimmed = tokens[:seq_len]
    attn_trimmed = attn[:seq_len, :seq_len]

    fig = px.imshow(
        attn_trimmed,
        x=tokens_trimmed,
        y=tokens_trimmed,
        color_continuous_scale="Blues",
        origin="upper",
        labels={"x": "Key tokens", "y": "Query tokens", "color": "Attention"},
        title=f"Attention heatmap – layer {layer}, head {head}",
    )

    container = st.container()
    # Explicit test-id marker so automated checks can find this region.
    container.markdown(
        '<div data-testid="attention-heatmap-container"></div>',
        unsafe_allow_html=True,
    )
    container.plotly_chart(fig, use_container_width=True)

