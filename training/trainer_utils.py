"""Training utilities: optimizer, LR scheduler with warmup, gradient clipping."""

from __future__ import annotations

from typing import Optional

import torch
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import LambdaLR

import config


def create_optimizer(model, lr: Optional[float] = None, weight_decay: float = 0.0) -> Optimizer:
    """Create an Adam optimizer with Transformer-friendly defaults.

    Defaults follow the original Transformer paper: betas=(0.9, 0.98), eps=1e-9.
    """

    learning_rate = lr if lr is not None else config.learning_rate
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=weight_decay,
    )
    return optimizer


def create_scheduler(optimizer: Optimizer, d_model: int, warmup_steps: int) -> LambdaLR:
    """Create a learning-rate scheduler with warmup + inverse-sqrt decay."""

    def lr_lambda(step: int) -> float:
        step = max(1, step)
        scale = d_model ** -0.5
        return scale * min(step ** -0.5, step * (warmup_steps ** -1.5))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def clip_gradients(model, max_norm: Optional[float] = None) -> float:
    """Clip gradients by global norm and return the unclipped norm."""

    if max_norm is None:
        max_norm = config.max_grad_norm
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return float(total_norm)

