import json
import os
import sys
from pathlib import Path

import torch

# Ensure the project root (which contains the "model" package) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from model.transformer_encoder import TransformerEncoder


def verify_attention() -> None:
    """Verify attention shapes via a minimal TransformerEncoder.

    This builds a tiny encoder and inspects the tensor shapes at the sequence
    representation level (before the classifier) and of one layer's attention
    weights. The expected shapes are:

        input_shape:  [1, 10, 128]
        output_shape: [1, 10, 128]
        attention_weights_shape: [1, 4, 10, 10]
    """

    batch_size = 1
    seq_len = 10
    d_model = 128
    num_heads = 4
    vocab_size = 100
    num_labels = 2

    model = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=1,
        d_ff=256,
        max_seq_len=seq_len,
        num_labels=num_labels,
        dropout=0.0,
        use_sinusoidal_positional_encoding=True,
    )

    input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    # Manually reproduce the encoder pipeline so we can capture the
    # sequence-level representations rather than classifier logits.
    x = model.embedding(input_ids)
    x = model.positional_encoding(x)
    input_tensor = x.clone()  # (1, 10, 128)
    x = model.dropout(x)

    all_attn = []
    for layer in model.layers:
        x, attn = layer(x, attention_mask)
        all_attn.append(attn)

    output_tensor = x  # (1, 10, 128)
    attn_weights = all_attn[0]  # (1, 4, 10, 10)

    output_path = Path("verification/attention_output.json")
    output = {
        "input_shape": list(input_tensor.shape),
        "output_shape": list(output_tensor.shape),
        "attention_weights_shape": list(attn_weights.shape),
    }
    output_path.write_text(json.dumps(output, indent=2))


def verify_encodings() -> None:
    from model.positional_encoding import LearnedPositionalEncoding, SinusoidalPositionalEncoding

    batch_size = 1
    seq_len = 20
    d_model = 128

    x = torch.zeros((batch_size, seq_len, d_model))

    sinusoidal = SinusoidalPositionalEncoding(d_model, max_len=seq_len)
    learned = LearnedPositionalEncoding(d_model, max_len=seq_len)

    sinusoidal_out = sinusoidal(x.clone())
    learned_out = learned(x.clone())

    output_path = Path("verification/encodings_output.json")
    output = {
        "sinusoidal_encoding_shape": list(sinusoidal_out.shape),
        "learned_encoding_shape": list(learned_out.shape),
    }
    output_path.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    verify_attention()
    verify_encodings()
