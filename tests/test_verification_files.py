import json
from pathlib import Path


def test_attention_verification_file_shapes() -> None:
    attention_path = Path("verification/attention_output.json")
    assert attention_path.is_file(), "attention_output.json not found; run verification/verify.py first."

    data = json.loads(attention_path.read_text())
    assert data["input_shape"] == [1, 10, 128]
    assert data["output_shape"] == [1, 10, 128]
    assert data["attention_weights_shape"] == [1, 4, 10, 10]


def test_encodings_verification_file_shapes() -> None:
    encodings_path = Path("verification/encodings_output.json")
    assert encodings_path.is_file(), "encodings_output.json not found; run verification/verify.py first."

    data = json.loads(encodings_path.read_text())
    assert data["sinusoidal_encoding_shape"] == [1, 20, 128]
    assert data["learned_encoding_shape"] == [1, 20, 128]

