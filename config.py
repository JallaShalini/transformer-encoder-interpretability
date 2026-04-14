"""Global configuration for the Transformer encoder interpretability project.

This file centralizes model, training, dataset, and path settings so they can be
shared between the training pipeline, verification scripts, and Streamlit app.
"""

# ----------------------
# Model configuration
# ----------------------

d_model: int = 128
num_heads: int = 4
num_layers: int = 2
d_ff: int = 512
max_seq_len: int = 256
dropout: float = 0.1

# ----------------------
# Training configuration
# ----------------------

batch_size: int = 32
num_epochs: int = 5
learning_rate: float = 3e-4
warmup_steps: int = 4000
max_grad_norm: float = 1.0

# ----------------------
# Dataset / task configuration
# ----------------------

# Example: GLUE SST-2 sentiment classification
dataset_name: str = "glue"
dataset_config_name: str = "sst2"
text_column: str = "sentence"
label_column: str = "label"

# Optional local cache / overrides
dataset_cache_dir: str | None = None

# ----------------------
# Paths configuration
# ----------------------

artifacts_dir: str = "artifacts"
vocab_path: str = f"{artifacts_dir}/vocab.json"
label_map_path: str = f"{artifacts_dir}/label_map.json"
training_config_path: str = f"{artifacts_dir}/training_config.json"

logs_dir: str = "logs"
logs_path: str = f"{logs_dir}/training_metrics.csv"

models_dir: str = "models"
model_output_path: str = f"{models_dir}/final_model.pth"

snapshots_dir: str = "snapshots"
verification_dir: str = "verification"


def as_dict() -> dict:
	"""Return a JSON-serializable view of the core configuration.

	This is used to populate artifacts/training_config.json so external tools
	(e.g. the Streamlit app) can read configuration without importing Python.
	"""

	return {
		"model": {
			"d_model": d_model,
			"num_heads": num_heads,
			"num_layers": num_layers,
			"d_ff": d_ff,
			"max_seq_len": max_seq_len,
			"dropout": dropout,
		},
		"training": {
			"batch_size": batch_size,
			"num_epochs": num_epochs,
			"learning_rate": learning_rate,
			"warmup_steps": warmup_steps,
			"max_grad_norm": max_grad_norm,
		},
		"dataset": {
			"dataset_name": dataset_name,
			"dataset_config_name": dataset_config_name,
			"text_column": text_column,
			"label_column": label_column,
			"dataset_cache_dir": dataset_cache_dir,
		},
		"paths": {
			"artifacts_dir": artifacts_dir,
			"vocab_path": vocab_path,
			"label_map_path": label_map_path,
			"training_config_path": training_config_path,
			"logs_dir": logs_dir,
			"logs_path": logs_path,
			"models_dir": models_dir,
			"model_output_path": model_output_path,
			"snapshots_dir": snapshots_dir,
			"verification_dir": verification_dir,
		},
	}

