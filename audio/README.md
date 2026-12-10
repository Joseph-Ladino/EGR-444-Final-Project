# Audio Subsystem

Transcribes spoken commands with `faster-whisper` and classifies them into **136 classes** (`135` component bins plus `NONE`) using a Temporal Convolutional Network (TCN) and rule-based safety checks.

## Pipeline Flow
1. **Data and checks (`scripts/generate_tcn_dataset.py` -> `scripts/check_data.py`):** Generates `data/tcn_training_data.csv` and verifies row counts, missing/blank values, phrase uniqueness, class balance, and NONE fallback coverage.
2. **Splitting and encoding (`src/dataset.py`):** Normalizes text, creates an in-memory 80/10/10 train/val/test split and builds the character vocabulary strictly from the training portion to avoid leakage.
3. **Training and evaluation (`src/train.py` + `config/yaml`):** Fits the model, tracks validation accuracy to save the best checkpoint and training curves, and reports final accuracy on the held-out test set.
4. **Speech to intent (`src/stt.py` -> `src/predict.py`):** Converts speech to text and filters predictions through confidence, verb, and resistor/capacitor checks before returning a bin ID or fallback status.

## Directory Structure

### `data/`
- `tcn_training_data.csv`: 81,600 synthetic command rows (600 per class).
- `BIN_IDS.txt`: Ordered target labels with NONE last.

### `config/`
- `tcn.yaml`, `tcn2.yaml`: TCN hyperparameters, paths, and seeds.
- `encoder.yaml`, `encoder2.yaml`: Transformer encoder baseline configs for comparison.

### `src/`
- `dataset.py`: Text normalization, seeded 80/10/10 split, training-only vocab build, encoding, and DataLoader setup.
- `model.py`: Model architecture builder.
- `train.py`: Training loop, scheduler, checkpointing, test evaluation, and curve plotting.
- `predict.py`: Checkpoint inference and fallback guards (`FALLBACK_NONE`, `FALLBACK_NO_VERB`, `FALLBACK_LOW_CONF`, `FALLBACK_TYPE_MISMATCH`).
- `stt.py`: `faster-whisper` transcription wrapper.

### `scripts/`
- `generate_tcn_dataset.py`: Builds the synthetic dataset CSV.
- `check_data.py`: Prints dataset integrity and class summary stats.
- `test_stt.py`: Runs STT on `samples/mic_test.wav`.
- `test_predict.py`: Runs sample intent and fallback tests.

### `checkpoints/`
- `tcn_bin_classifier.pt`, `tcn_training_curves.png`: Saved TCN weights, mappings, and plots.
- `encoder_best.pt`, `encoder_training_curves.png`: Saved baseline encoder weights and plots.

### `samples/`
- `mic_test.wav`: Sample audio clip for local STT checks.