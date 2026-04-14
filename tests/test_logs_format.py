from pathlib import Path


def test_training_metrics_csv_format_and_values() -> None:
    path = Path("logs/training_metrics.csv")
    assert path.is_file(), "logs/training_metrics.csv not found; run a training epoch first."

    lines = path.read_text().strip().splitlines()
    assert lines, "training_metrics.csv is empty."

    header = lines[0].strip()
    assert header == "epoch,layer,head,attention_entropy"

    for line in lines[1:]:
        parts = line.split(",")
        assert len(parts) == 4
        epoch_str, layer_str, head_str, entropy_str = parts
        epoch = int(epoch_str)
        layer = int(layer_str)
        head = int(head_str)
        entropy = float(entropy_str)

        assert epoch >= 1
        assert layer >= 0
        assert head >= 0
        assert entropy >= 0.0

