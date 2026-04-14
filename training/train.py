"""Main training script for the Transformer encoder.

This module orchestrates the full training loop:
- Loads configuration and dataloaders
- Builds the TransformerEncoder model
- Sets up optimizer, LR scheduler with warmup, and gradient clipping
- Trains for the configured number of epochs
- Logs attention entropy and saves attention snapshots
- Saves the final trained weights to models/final_model.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch
from torch import nn

import config
from training.dataset import get_dataloaders
from training.trainer_utils import create_optimizer, create_scheduler, clip_gradients
from training.metrics import mean_head_entropy_per_layer
from training.callbacks import log_attention_entropy, save_attention_snapshot
from model.transformer_encoder import build_encoder_from_artifacts


def train(
    num_epochs: Optional[int] = None,
    device: Optional[str] = None,
    max_steps_per_epoch: Optional[int] = None,
) -> None:
    """Run the training loop.

    Args:
        num_epochs: If provided, overrides config.num_epochs.
        device: Optional device string (e.g. "cuda", "cpu"). If None, uses
            CUDA when available, otherwise CPU.
        max_steps_per_epoch: Optional limit on the number of training batches
            per epoch (useful for quick smoke tests).
    """

    cfg = config
    epochs = num_epochs if num_epochs is not None else cfg.num_epochs

    # Data
    train_loader, val_loader = get_dataloaders(cfg)

    # Device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    # Model
    model = build_encoder_from_artifacts(
        training_config_path=cfg.training_config_path,
        vocab_path=cfg.vocab_path,
        label_map_path=cfg.label_map_path,
    )
    model.to(torch_device)

    # Optimizer, scheduler, loss
    optimizer = create_optimizer(model)
    scheduler = create_scheduler(optimizer, d_model=cfg.d_model, warmup_steps=cfg.warmup_steps)
    criterion = nn.CrossEntropyLoss()

    # Fixed validation batch for entropy/snapshot logging
    fixed_batch_path = Path(cfg.artifacts_dir) / "fixed_validation_batch.pt"
    if not fixed_batch_path.is_file():
        raise FileNotFoundError(f"Expected fixed validation batch at {fixed_batch_path}")
    fixed_batch = torch.load(fixed_batch_path)

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for step, batch in enumerate(train_loader, start=1):
            if max_steps_per_epoch is not None and step > max_steps_per_epoch:
                break

            input_ids = batch["input_ids"].to(torch_device)
            attention_mask = batch["attention_mask"].to(torch_device)
            labels = batch["labels"].to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids, attention_mask=attention_mask, return_attn=False)
            loss = criterion(logits, labels)
            loss.backward()
            clip_gradients(model)
            optimizer.step()
            scheduler.step()
            global_step += 1

        # After each epoch, compute attention entropy and save snapshots using
        # the fixed validation batch.
        model.eval()
        with torch.no_grad():
            fb = {
                "input_ids": fixed_batch["input_ids"].to(torch_device),
                "attention_mask": fixed_batch["attention_mask"].to(torch_device),
                "labels": fixed_batch["labels"].to(torch_device),
            }
            _, attn_per_layer = model(
                fb["input_ids"],
                attention_mask=fb["attention_mask"],
                return_attn=True,
            )
            layer_head_entropy = mean_head_entropy_per_layer(attn_per_layer)

        log_attention_entropy(epoch=epoch, layer_head_entropy=layer_head_entropy, log_path=cfg.logs_path)

        tag = "final" if epoch == epochs else None
        save_attention_snapshot(
            epoch=epoch,
            model=model,
            batch=fb,
            snapshots_dir=cfg.snapshots_dir,
            tag=tag,
            device=torch_device,
        )

    # Save final model
    Path(cfg.models_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.model_output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Transformer encoder on SST-2.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs from config.")
    parser.add_argument("--device", type=str, default=None, help="Device to train on (e.g. cuda or cpu).")
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=None,
        help="Optional limit on training steps per epoch (for quick tests).",
    )
    args = parser.parse_args()

    train(
        num_epochs=args.epochs,
        device=args.device,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )

