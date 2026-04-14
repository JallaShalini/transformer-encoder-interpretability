# Transformer Encoder Interpretability

## Project Overview

This repository contains a small Transformer encoder trained from scratch on
the GLUE SST-2 sentiment classification task, together with an
interpretability-focused workflow:

- A PyTorch implementation of a Transformer encoder and attention utilities.
- A training pipeline that logs attention entropy metrics and saves
	verification artifacts.
- A Streamlit dashboard that visualizes token-level attention, head-wise
	entropy over training, and simple token-attribution summaries.

The goal is not to build a state-of-the-art model, but to provide a compact,
end-to-end example of how to inspect and reason about Transformer attention.

---

## Architecture

- **Model**  
	The core model is a Transformer encoder implemented in PyTorch
	(see [model](model) and [config.py](config.py)) with:
	- Hidden dimension `d_model = 128`
	- `num_layers = 2` encoder layers
	- `num_heads = 4` attention heads per layer
	- Feed-forward dimension `d_ff = 512`
	- Maximum sequence length `max_seq_len = 256`

- **Training pipeline**  
	The training code under [training](training) handles:
	- Building a simple tokenizer and vocabulary.
	- Loading GLUE SST-2 via the `datasets` library.
	- Training the encoder and logging per-head attention entropy to
		[logs/training_metrics.csv](logs/training_metrics.csv).
	- Exporting a JSON configuration to
		[artifacts/training_config.json](artifacts/training_config.json).

- **Interpretability / Streamlit app**  
	The Streamlit app in [app](app) and [app.py](app.py):
	- Loads the trained model and tokenizer from artifacts.
	- Visualizes attention heatmaps for selected layers/heads.
	- Shows head-wise attention entropy over training epochs.
	- Provides a simple token-attribution view based on aggregated attention.

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone <this-repo-url>
cd transformer-encoder-interpretability
```

### 2. Create and activate a virtual environment

On Windows (PowerShell):

```bash
python -m venv venv
venv\Scripts\Activate.ps1
```

On macOS / Linux (bash):

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Environment variables (.env)

An example env file is provided at [.env.example](.env.example). To create
your own `.env`:

```bash
cp .env.example .env   # or copy via Explorer on Windows
```

The key variables are:

- `APP_PORT` – Port for the Streamlit app (default `8501`).
- `MODEL_PATH` – Path to the trained model weights
	(default `models/final_model.pth`).
- `TRAINING_CONFIG_PATH` – Path to
	[artifacts/training_config.json](artifacts/training_config.json).
- `DATASET_CACHE_DIR` – Optional override for the HuggingFace datasets cache
	directory (can be left empty to use the default).

The application also respects additional optional environment variables
(`VOCAB_PATH`, `LABEL_MAP_PATH`, `LOGS_PATH`, `SNAPSHOTS_DIR`) but for a
standard run the defaults from [config.py](config.py) are sufficient.

---

## Training

To train the Transformer encoder from scratch and produce all necessary
artifacts, run:

```bash
python train.py
```

By default this will:

- Train on GLUE SST-2 using the hyperparameters from [config.py](config.py).
- Save the trained model weights to
	[models/final_model.pth](models/final_model.pth).
- Export the training configuration to
	[artifacts/training_config.json](artifacts/training_config.json) using
	`config.as_dict()`.
- Save the vocabulary and label map to
	[artifacts/vocab.json](artifacts/vocab.json) and
	[artifacts/label_map.json](artifacts/label_map.json).
- Log per-head attention entropy metrics to
	[logs/training_metrics.csv](logs/training_metrics.csv).
- Optionally create attention snapshot `.pt` files under
	[snapshots](snapshots) for a fixed validation batch.

Once training completes, the Streamlit app and verification scripts will
consume these artifacts.

---

## Verification

The verification step checks that the trained model and artifacts behave as
expected and produces JSON files that can be inspected or tested.

Run:

```bash
python verification/verify.py
```

This script reads the saved model, configuration, and snapshots, and produces
JSON summaries under [verification](verification), including for example:

- [verification/attention_output.json](verification/attention_output.json)
- [verification/encodings_output.json](verification/encodings_output.json)

These files are used by the test suite to confirm tensor shapes and basic
properties of the model outputs.

---

## Streamlit App

### Run locally

With your virtual environment activated and artifacts in place, you can launch
the interpretability dashboard with:

```bash
streamlit run app.py
```

By default, the app will bind to `localhost:8501` (or the port specified in
`APP_PORT`). The main features are:

- Text input for a custom sentence.
- Layer/head selectors for attention heatmaps.
- An entropy dashboard showing how attention entropy evolves over training.
- A simple token-attribution bar chart based on aggregated attention.

### Run via Docker / docker-compose

This project also includes a minimal Docker setup under [docker](docker) and a
`docker-compose.yml` at the repo root.

1. Ensure [.env](.env) exists (see the setup section above).  
2. Build and start the container:

	 ```bash
	 docker-compose up --build
	 ```

3. Open a browser at `http://localhost:8501` (or the port you configured) to
	 access the Streamlit dashboard running inside the container.

The Docker image uses CPU-only PyTorch wheels and points at the same
artifact paths as the local setup.

---

## Tests

The repository includes a small pytest-based test suite under [tests](tests)
that checks:

- Model output and attention shapes.
- The structure and contents of the verification JSON files.
- The format of [logs/training_metrics.csv](logs/training_metrics.csv).
- A basic smoke test that the Streamlit app starts and responds.

To run the tests:

```bash
pytest -q
```

Running the tests is a good way to confirm that training, verification, and
artifacts are all in a consistent state.

---

## Interpretability Notes and Limitations

- The model is intentionally small and trained on a single task (SST-2). The
	attention patterns are informative but should not be over-generalized to
	large-scale language models.
- Attention heatmaps show where the model routes information, but they are not
	a complete explanation of the model's behavior. Attention-weight-based
	token importance is a heuristic.
- Head-wise entropy is logged as a scalar summary of how "sharp" or
	"diffuse" attention is, but similar entropy values can correspond to very
	different qualitative patterns.
- The dashboard and notebook in [notebooks](notebooks) are meant for
	exploration and education, not for automated benchmarking.

---

## Final Checks

Before considering the project "done", you can verify the following:

- **Secrets**  
	No API keys or other secrets are committed. The default `.env.example`
	only contains local paths and a port number.

- **Env file**  
	[.env.example](.env.example) is up to date with the variables used by the
	app and Docker setup. Your own `.env` should mirror this structure.

- **Required folders and artifacts**  
	The following directories exist and contain the expected files after
	training and verification:
	- [artifacts](artifacts): `vocab.json`, `label_map.json`,
		`training_config.json`.
	- [logs](logs): `training_metrics.csv` (non-empty, with reasonable
		attention entropy values).
	- [models](models): `final_model.pth`.
	- [snapshots](snapshots): snapshot `.pt` files such as `epoch_1_weights.pt`
		and `final_epoch_weights.pt`.
	- [verification](verification): JSON files like
		`attention_output.json` and `encodings_output.json`.

- **Tests pass**  
	All tests in [tests](tests) pass when you run `pytest -q` in the activated
	virtual environment.

If all of the above checks succeed, you have a complete, reproducible
Transformer encoder interpretability demo that is ready to explore, extend, or
use as a reference for future projects.

