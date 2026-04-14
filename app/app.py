from __future__ import annotations

from typing import List, Tuple

import streamlit as st
import torch

from app.components.entropy_dashboard import render_entropy_dashboard
from app.components.heatmap import render_attention_heatmap
from app.components.token_attribution import render_token_attribution
from app import utils


@st.cache_resource
def _load_model_and_tokenizer():
    paths = utils.get_paths()
    model = utils.load_model(paths=paths, device="cpu")
    tokenizer = utils.load_tokenizer(paths=paths)
    label_map = utils.load_label_map_for_app(paths=paths)
    return model, tokenizer, label_map, paths


@st.cache_data
def _load_metrics_df():
    paths = utils.get_paths()
    return utils.load_metrics_df(paths=paths)


def _get_model_meta(model) -> Tuple[int, int]:
    """Infer number of layers and heads from the model instance."""

    num_layers = len(getattr(model, "layers", []))
    num_heads = None
    if num_layers > 0:
        first_layer = model.layers[0]
        mha = getattr(first_layer, "self_attn", None)
        num_heads = getattr(mha, "num_heads", None)
    if num_heads is None:
        num_heads = 1
    return num_layers, num_heads


def main() -> None:
    st.set_page_config(page_title="Transformer Encoder Interpretability", layout="wide")

    model, tokenizer, label_map, paths = _load_model_and_tokenizer()
    metrics_df = _load_metrics_df()
    num_layers, num_heads = _get_model_meta(model)

    st.title("Transformer Encoder Interpretability Dashboard")

    # Sidebar controls
    st.sidebar.header("Controls")
    st.sidebar.write("Select layer/head for attention visualization and epoch for entropy.")

    layer_idx = st.sidebar.selectbox(
        "Layer",
        options=list(range(num_layers)) if num_layers > 0 else [0],
        index=0,
    )
    head_idx = st.sidebar.selectbox(
        "Head",
        options=list(range(num_heads)) if num_heads > 0 else [0],
        index=0,
    )

    available_epochs: List[int] = []
    if not metrics_df.empty and "epoch" in metrics_df.columns:
        available_epochs = sorted(metrics_df["epoch"].unique().tolist())
    selected_epoch = None
    if available_epochs:
        selected_epoch = st.sidebar.selectbox("Entropy epoch", options=available_epochs, index=len(available_epochs) - 1)

    # Main input + analysis
    default_text = "This movie was surprisingly good and well-acted."
    user_text = st.text_input("Enter a sentence to analyze", value=default_text)

    analyze = st.button("Analyze")

    if analyze and user_text.strip():
        device = "cpu"
        batch, tokens, valid_length = utils.preprocess_text(user_text, tokenizer, device=device)

        # Trim tokens/sequence to non-padding positions for visualization.
        seq_len = valid_length if valid_length > 0 else len(tokens)
        tokens_trimmed = tokens[:seq_len]

        with torch.no_grad():
            logits, attn_per_layer = model(
                batch["input_ids"],
                attention_mask=batch["attention_mask"],
                return_attn=True,
            )

        # Prediction summary
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        pred_idx = int(torch.argmax(logits, dim=-1).item())
        pred_label = label_map.get(pred_idx, str(pred_idx))

        st.subheader("Prediction")
        st.write(f"Predicted label: **{pred_label}**")
        st.write({label_map.get(i, str(i)): float(p) for i, p in enumerate(probs)})

        # Prepare attention for selected layer/head and trim to valid tokens.
        attn_matrix = None
        if attn_per_layer and 0 <= layer_idx < len(attn_per_layer):
            layer_attn = attn_per_layer[layer_idx]  # (batch, heads, seq, seq)
            if layer_attn is not None and layer_attn.ndim == 4:
                attn_matrix_full = layer_attn[0, head_idx].cpu()
                attn_matrix = attn_matrix_full[:seq_len, :seq_len]

        st.subheader("Attention heatmap")
        render_attention_heatmap(layer_idx, head_idx, tokens_trimmed, attn_matrix)

        # Token attribution using all layers/heads; trim attention tensors.
        attn_trimmed: List[torch.Tensor] = []
        if attn_per_layer:
            for a in attn_per_layer:
                if a is None or a.ndim != 4:
                    continue
                attn_trimmed.append(a[:, :, :seq_len, :seq_len])

        render_token_attribution(tokens_trimmed, attn_trimmed, target_position=0)

    # Entropy dashboard (uses full metrics, independent of input text).
    st.subheader("Attention entropy across training")
    render_entropy_dashboard(metrics_df, epoch=selected_epoch, layer=None, head=None)

