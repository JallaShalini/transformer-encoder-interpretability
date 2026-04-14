from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st


def render_entropy_dashboard(
    df: pd.DataFrame,
    epoch: Optional[int] = None,
    layer: Optional[int] = None,
    head: Optional[int] = None,
) -> None:
    """Render a bar chart of attention entropies.

    The DataFrame is expected to come from logs/training_metrics.csv
    with columns: epoch, layer, head, attention_entropy.
    """

    container = st.container()
    container.markdown(
        '<div data-testid="entropy-dashboard-container"></div>',
        unsafe_allow_html=True,
    )

    if df is None or df.empty:
        container.write("No training metrics available.")
        return

    df_plot = df.copy()

    if epoch is not None and "epoch" in df_plot.columns:
        df_plot = df_plot[df_plot["epoch"] == epoch]
    elif "epoch" in df_plot.columns:
        # Default to final epoch if not specified.
        last_epoch = int(df_plot["epoch"].max())
        df_plot = df_plot[df_plot["epoch"] == last_epoch]
        epoch = last_epoch

    if layer is not None and "layer" in df_plot.columns:
        df_plot = df_plot[df_plot["layer"] == layer]

    if head is not None and "head" in df_plot.columns:
        df_plot = df_plot[df_plot["head"] == head]

    if df_plot.empty:
        container.write("No entropy data for the selected filters.")
        return

    df_plot = df_plot.sort_values("attention_entropy", ascending=False)
    df_plot["layer_head"] = df_plot["layer"].astype(str) + ":" + df_plot["head"].astype(str)

    fig = px.bar(
        df_plot,
        x="layer_head",
        y="attention_entropy",
        labels={"layer_head": "Layer:Head", "attention_entropy": "Attention entropy"},
        title=f"Attention entropy – epoch {epoch}",
    )

    container.plotly_chart(fig, use_container_width=True)

