"""Dataset and dataloader utilities for sentiment classification (SST-2).

This module wires together Hugging Face Datasets, the SimpleTokenizer, and
PyTorch DataLoader objects. It also saves a fixed validation batch for later
attention snapshot generation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset

import config
from .tokenizer import SimpleTokenizer


class TextClassificationDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[List[int]]], labels: List[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:  # type: ignore[override]
        item = {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx], dtype=torch.long),
            "attention_mask": torch.tensor(
                self.encodings["attention_mask"][idx], dtype=torch.long
            ),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
        return item


@dataclass
class Dataloaders:
    train_loader: DataLoader
    val_loader: DataLoader


def _build_or_load_tokenizer() -> SimpleTokenizer:
    vocab_path = Path(config.vocab_path)
    if vocab_path.is_file():
        # If a vocab file exists but is effectively empty (e.g., initial
        # scaffold wrote an empty dict), rebuild it from the training data.
        tokenizer = SimpleTokenizer.load_from_file(vocab_path)
        if tokenizer.vocab:
            return tokenizer

    # Build tokenizer from training texts
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_config_name,
        cache_dir=config.dataset_cache_dir,
    )
    train_texts = [ex[config.text_column] for ex in dataset["train"]]

    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(train_texts)
    tokenizer.save_vocab(vocab_path)
    return tokenizer


def _build_or_load_label_map(dataset) -> Dict[int, str]:
    label_map_path = Path(config.label_map_path)
    if label_map_path.is_file():
        data = json.loads(label_map_path.read_text())
        return {int(k): v for k, v in data.items()}

    # Derive label names from dataset features if available
    features = dataset["train"].features
    label_info = features[config.label_column]
    if hasattr(label_info, "names"):
        label_names = list(label_info.names)
    else:
        # Fallback: stringified indices
        num_labels = int(max(example[config.label_column] for example in dataset["train"])) + 1
        label_names = [str(i) for i in range(num_labels)]

    label_map = {i: name for i, name in enumerate(label_names)}
    # Persist as {"0": "negative", ...}
    label_map_path.parent.mkdir(parents=True, exist_ok=True)
    label_map_path.write_text(json.dumps({str(k): v for k, v in label_map.items()}, indent=2))
    return label_map


def _encode_split(split, tokenizer: SimpleTokenizer, max_length: int) -> Tuple[Dict[str, List[List[int]]], List[int]]:
    input_ids_list: List[List[int]] = []
    attention_masks_list: List[List[int]] = []
    labels: List[int] = []

    for example in split:
        text = example[config.text_column]
        label = int(example[config.label_column])
        input_ids, attention_mask = tokenizer.encode(text, max_length=max_length)
        input_ids_list.append(input_ids)
        attention_masks_list.append(attention_mask)
        labels.append(label)

    encodings = {"input_ids": input_ids_list, "attention_mask": attention_masks_list}
    return encodings, labels


def get_dataloaders(cfg=config) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders for SST-2.

    Also ensures that the vocabulary and label map artifacts are materialized
    and that a fixed validation batch is saved to
    artifacts/fixed_validation_batch.pt for later use by snapshot callbacks.
    """

    dataset = load_dataset(
        cfg.dataset_name,
        cfg.dataset_config_name,
        cache_dir=cfg.dataset_cache_dir,
    )

    # Build/load tokenizer and label map
    tokenizer = _build_or_load_tokenizer()
    _ = _build_or_load_label_map(dataset)

    max_length = cfg.max_seq_len

    train_encodings, train_labels = _encode_split(dataset["train"], tokenizer, max_length)
    val_split_name = "validation" if "validation" in dataset else "validation_matched"
    val_encodings, val_labels = _encode_split(dataset[val_split_name], tokenizer, max_length)

    train_dataset = TextClassificationDataset(train_encodings, train_labels)
    val_dataset = TextClassificationDataset(val_encodings, val_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    # Save a fixed small batch of validation data once
    fixed_batch_path = Path(config.artifacts_dir) / "fixed_validation_batch.pt"
    if not fixed_batch_path.is_file():
        for batch in val_loader:
            torch.save(batch, fixed_batch_path)
            break

    return train_loader, val_loader


if __name__ == "__main__":
    # Convenience entry point to quickly materialize vocab, label map,
    # dataloaders, and the fixed validation batch.
    train_loader, val_loader = get_dataloaders(config)
    print("Train batches:", len(train_loader), "Val batches:", len(val_loader))

