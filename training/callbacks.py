"""Callback utilities for logging and attention snapshot saving."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor


def log_attention_entropy(
    epoch: int,
    layer_head_entropy: Tensor,
    log_path: str,
) -> None:
    """Append attention entropy metrics to a CSV log.

    Format: epoch,layer,head,attention_entropy
    """

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = "epoch,layer,head,attention_entropy\n"
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(header)

    num_layers, num_heads = layer_head_entropy.shape

    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        for layer_idx in range(num_layers):
            for head_idx in range(num_heads):
                entropy_value = float(layer_head_entropy[layer_idx, head_idx].item())
                writer.writerow([epoch, layer_idx, head_idx, entropy_value])


def save_attention_snapshot(
    epoch: int,
    model,
    batch: Dict[str, Tensor],
    snapshots_dir: str,
    tag: str | None = None,
    device: torch.device | str | None = None,
) -> Path:
    """Run the model on a fixed batch and save attention weights.

    Saved structure: a dict mapping "layer_{i}" -> attention tensor of shape
    (batch, heads, seq_len, seq_len).
    """

    if device is None:
        device = next(model.parameters()).device

    model_device = torch.device(device)
    model.eval()

    input_ids = batch["input_ids"].to(model_device)
    attention_mask = batch["attention_mask"].to(model_device)

    with torch.no_grad():
        _, attn_per_layer = model(input_ids, attention_mask=attention_mask, return_attn=True)

    attn_dict = {f"layer_{i}": attn.cpu() for i, attn in enumerate(attn_per_layer)}

    snapshots_path = Path(snapshots_dir)
    snapshots_path.mkdir(parents=True, exist_ok=True)

    if epoch == 1 and tag is None:
        filename = "epoch_1_weights.pt"
    elif tag == "final":
        filename = "final_epoch_weights.pt"
    else:
        filename = f"epoch_{epoch}_weights.pt"

    out_path = snapshots_path / filename
    # Legacy serialization avoids some zipfile issues on Windows.
    torch.save(attn_dict, out_path, _use_new_zipfile_serialization=False)
    return out_path


def log_training_metrics(*args, **kwargs) -> None:
    """Backward-compatible no-op wrapper kept for earlier scaffolding."""

    return None

