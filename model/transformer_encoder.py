from typing import Dict, List, Optional, Tuple

import json
from pathlib import Path

import torch
from torch import nn

from .encoder_layer import EncoderLayer
from .positional_encoding import LearnedPositionalEncoding, SinusoidalPositionalEncoding


class TransformerEncoder(nn.Module):
    """Transformer encoder with optional classification head.

    This module stacks multiple `EncoderLayer` blocks on top of token and
    positional embeddings, and returns logits for classification tasks plus
    (optionally) a list of attention maps, one per layer.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        max_seq_len: int,
        num_labels: int,
        dropout: float = 0.1,
        use_sinusoidal_positional_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_labels = num_labels

        self.embedding = nn.Embedding(vocab_size, d_model)
        if use_sinusoidal_positional_encoding:
            self.positional_encoding = SinusoidalPositionalEncoding(d_model, max_seq_len)
        else:
            self.positional_encoding = LearnedPositionalEncoding(d_model, max_seq_len)

        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Forward pass through the encoder.

        Args:
            input_ids: LongTensor of shape (batch_size, seq_len).
            attention_mask: Optional mask of shape (batch_size, seq_len) where
                1 indicates tokens to attend to and 0 indicates padding.
            return_attn: If True, also return a list of attention weight
                tensors of shape (batch_size, num_heads, seq_len, seq_len),
                one per encoder layer.
        """

        x = self.embedding(input_ids)
        x = self.positional_encoding(x)
        x = self.dropout(x)

        all_attn: List[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, attention_mask)
            if return_attn:
                all_attn.append(attn)

        # Classification head on [CLS] token (assumed to be position 0)
        cls_tokens = x[:, 0]
        logits = self.classifier(cls_tokens)

        if return_attn:
            return logits, all_attn
        return logits, None


def load_label_map(label_map_path: str) -> Dict[int, str]:
    """Load integer-to-label mapping from JSON.

    The JSON is expected to map stringified integers to label names, e.g.:
    {"0": "negative", "1": "positive"}.
    """

    path = Path(label_map_path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    return {int(k): v for k, v in data.items()}


def build_encoder_from_artifacts(
    training_config_path: str,
    vocab_path: str,
    label_map_path: str,
    use_sinusoidal_positional_encoding: bool = True,
) -> TransformerEncoder:
    """Construct a TransformerEncoder instance using artifact/config files.

    This helper is primarily used by the Streamlit app and verification code
    to ensure the model architecture matches the configuration used at
    training time.
    """

    config_data = json.loads(Path(training_config_path).read_text(encoding="utf-8"))
    model_cfg = config_data["model"]
    dataset_cfg = config_data["dataset"]

    # Determine number of labels from label map
    label_map = load_label_map(label_map_path)
    num_labels = len(label_map) if label_map else 2

    # Determine vocab size from vocab.json
    vocab_path_obj = Path(vocab_path)
    try:
        vocab_text = vocab_path_obj.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Handle artifacts written with a different default encoding
        vocab_text = vocab_path_obj.read_text(encoding="latin-1")
    vocab_data = json.loads(vocab_text)
    vocab_size = len(vocab_data) if isinstance(vocab_data, dict) else 0
    if vocab_size == 0:
        # Fallback to a small dummy vocab size to allow verification scripts
        vocab_size = 100

    encoder = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=model_cfg["d_model"],
        num_heads=model_cfg["num_heads"],
        num_layers=model_cfg["num_layers"],
        d_ff=model_cfg["d_ff"],
        max_seq_len=model_cfg["max_seq_len"],
        num_labels=num_labels,
        dropout=model_cfg["dropout"],
        use_sinusoidal_positional_encoding=use_sinusoidal_positional_encoding,
    )

    return encoder
