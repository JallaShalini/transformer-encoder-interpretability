import importlib

import torch


def test_transformer_encoder_output_and_attention_shapes() -> None:
    """Verify logits and attention weight shapes for a tiny encoder."""

    model_module = importlib.import_module("model.transformer_encoder")
    TransformerEncoder = getattr(model_module, "TransformerEncoder")

    batch_size = 2
    seq_len = 10
    d_model = 128
    num_heads = 4
    vocab_size = 50
    num_layers = 2
    num_labels = 2

    model = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=256,
        max_seq_len=seq_len,
        num_labels=num_labels,
    )

    input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

    logits, attn_per_layer = model(input_ids, attention_mask=attention_mask, return_attn=True)

    # Logits are for classification over num_labels.
    assert logits.shape == (batch_size, num_labels)

    assert attn_per_layer is not None
    assert len(attn_per_layer) == num_layers
    for attn in attn_per_layer:
        assert attn.shape == (batch_size, num_heads, seq_len, seq_len)

