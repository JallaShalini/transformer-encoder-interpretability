"""Utility helpers for the Streamlit interpretability app.

These functions load the trained model, tokenizer, metrics, and
attention snapshots using the same artifacts and configuration that
were used during training.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import torch
from torch import Tensor

import config
from model.transformer_encoder import (
    TransformerEncoder,
    build_encoder_from_artifacts,
    load_label_map,
)
from training.tokenizer import SimpleTokenizer


# Project root is the directory containing config.py
PROJECT_ROOT = Path(config.__file__).resolve().parent


def _resolve_path(env_name: str, default_relative: str) -> str:
    """Resolve a path using an env override or project-root-relative default.

    Env variables (if set) are honored first. If the resulting path is
    relative, it is interpreted relative to the project root so that
    notebooks or other entrypoints with a different working directory
    still find the artifacts correctly.
    """

    override = os.getenv(env_name)
    if override:
        path_obj = Path(override)
    else:
        path_obj = Path(default_relative)

    if path_obj.is_absolute():
        return str(path_obj)

    return str(PROJECT_ROOT / path_obj)


@dataclass(frozen=True)
class AppPaths:
    """Resolved paths for all artifacts used by the app."""

    vocab_path: str
    label_map_path: str
    training_config_path: str
    logs_path: str
    model_path: str
    snapshots_dir: str


def get_paths() -> AppPaths:
    """Return artifact paths, allowing environment overrides.

    Environment variables (if set) take precedence over values from
    config.py so the app can be pointed at alternative locations in
    Docker or other deployments.
    """

    return AppPaths(
        vocab_path=_resolve_path("VOCAB_PATH", config.vocab_path),
        label_map_path=_resolve_path("LABEL_MAP_PATH", config.label_map_path),
        training_config_path=_resolve_path("TRAINING_CONFIG_PATH", config.training_config_path),
        logs_path=_resolve_path("LOGS_PATH", config.logs_path),
        model_path=_resolve_path("MODEL_PATH", config.model_output_path),
        snapshots_dir=_resolve_path("SNAPSHOTS_DIR", config.snapshots_dir),
    )


def load_tokenizer(paths: AppPaths | None = None) -> SimpleTokenizer:
    """Load the SimpleTokenizer from the saved vocabulary artifact."""

    paths = paths or get_paths()
    return SimpleTokenizer.load_from_file(paths.vocab_path)


def load_label_map_for_app(paths: AppPaths | None = None) -> Dict[int, str]:
    """Load the integer -> label mapping used during training."""

    paths = paths or get_paths()
    return load_label_map(paths.label_map_path)


def _build_model(paths: AppPaths) -> TransformerEncoder:
    """Recreate the TransformerEncoder architecture from artifacts."""

    model = build_encoder_from_artifacts(
        training_config_path=paths.training_config_path,
        vocab_path=paths.vocab_path,
        label_map_path=paths.label_map_path,
    )
    return model


def load_model(paths: AppPaths | None = None, device: str = "cpu") -> TransformerEncoder:
    """Load the trained model weights and set the model to eval()."""

    paths = paths or get_paths()
    model = _build_model(paths)

    state_dict = torch.load(paths.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(torch.device(device))
    model.eval()
    return model


def preprocess_text(
    text: str,
    tokenizer: SimpleTokenizer,
    max_length: int | None = None,
    device: str = "cpu",
) -> Tuple[Dict[str, Tensor], List[str], int]:
    """Tokenize and numericalize input text for the model.

    Returns a tuple of (batch_tensors, tokens, valid_length) where
    batch_tensors contains single-example tensors compatible with the
    TransformerEncoder forward method.
    """

    if max_length is None:
        max_length = config.max_seq_len

    input_ids_list, attention_mask_list = tokenizer.encode(text, max_length)

    tokens: List[str] = [tokenizer.id_to_token_fn(i) for i in input_ids_list]
    valid_length = int(sum(attention_mask_list))

    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    attention_mask = torch.tensor([attention_mask_list], dtype=torch.long, device=device)

    batch = {"input_ids": input_ids, "attention_mask": attention_mask}
    return batch, tokens, valid_length


def load_metrics_df(paths: AppPaths | None = None) -> pd.DataFrame:
    """Load attention entropy metrics from CSV into a DataFrame."""

    paths = paths or get_paths()
    csv_path = Path(paths.logs_path)
    if not csv_path.is_file():
        return pd.DataFrame(columns=["epoch", "layer", "head", "attention_entropy"])

    df = pd.read_csv(csv_path)
    # Ensure expected dtypes
    for col in ("epoch", "layer", "head"):
        if col in df.columns:
            df[col] = df[col].astype(int)
    return df


def list_snapshot_files(paths: AppPaths | None = None) -> List[Path]:
    """List available attention snapshot files for the fixed batch."""

    paths = paths or get_paths()
    snap_dir = Path(paths.snapshots_dir)
    if not snap_dir.is_dir():
        return []
    return sorted(snap_dir.glob("*.pt"))


def load_snapshot(path: str | Path) -> Dict[str, Tensor]:
    """Load a single attention snapshot file (saved dict of tensors)."""

    return torch.load(Path(path), map_location="cpu")

