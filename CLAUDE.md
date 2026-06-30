# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install
uv python install 3.10 && uv venv --python 3.10 && uv sync
# With preprocessing extras (SimpleITK, torchio, seaborn, ndpatch)
uv sync --extra preprocess

# Lint
uv run ruff check .

# Sanity-check (no tests exist; use fast_dev_run instead)
uv run python train_pretext.py --fast_dev_run True --batch_size 2

# Syntax check all key modules
uv run python -m py_compile train_pretext.py train_latent_gen.py train_cnn_latent.py eval.py eval_cnn_latent.py datamodules/brain.py datamodules/brain_module.py algo/model.py
```

## Environment

Two env vars override `config/global_config.yml` defaults:

```bash
export DATASET_LOCATION=/path/to/preprocessed_head_ct   # default: ./data/head_ct
export EXPERIMENT_LOCATION=/path/to/logs                # default: ./logs/head_ct
```

## Architecture

This is a **healthy-only Head CT gatekeeper** pipeline using self-supervised learning. It trains only on normal (label=0) scans and flags anomalies at inference. There are three sequential stages:

### Stage 1 — Self-Supervised Encoder (`train_pretext.py`)
Trains a backbone (ResNet18/CNN3D/VGG) using **SimCLR** or **NNCLR** contrastive learning on 3D patches. The backbone learns to map normal CT patches into a latent space.

- Entry: `algo/model.py::get_experiment()` — constructs encoder + contrastive head
- Backbone definitions: `models/base.py` (ResNet_Encoder, CNN3D, VGG)
- Contrastive wrappers: `models/contrastive.py` (SimCLR, NNCLR)
- Algorithm Lightning modules: `algo/base_algo/simclr.py`, `algo/base_algo/nnclr_ContextAware.py`
- Logs to: `$EXPERIMENT_LOCATION/pretext/brain/<experiment>-<model_type>/<name>/version_*/`

### Stage 2 — OOD Model Fitting (`train_latent_gen.py`)
Loads the frozen encoder from Stage 1, extracts latent vectors for all train/val patches, then fits one-class models (currently **GMM** via `latent_gen/gmm_general.py`) on the healthy latent space. Sets a specificity-controlled threshold.

- Entry: `train_latent_gen.py::main(path, target_specificity=0.95)`
- OOD model base: `latent_gen/ood_model.py::Abstract_OOD` → `GaussianMixtureOOD`
- Available model configs: `config/latent_model.py::model_dicts`
- Threshold saved to: `<pretext_run>/results_plot_0/GMM 1 Comp/gatekeeper_threshold.yaml`
- Intermediate latents cached in: `<pretext_run>/tmp/` as `.npz` files

### Stage 3 — Inference (`predict_gatekeeper.py`)
Runs the fitted gatekeeper on `split=test` patches from the manifest. Outputs a CSV with `score`, `threshold`, `decision` (pass/reject).

### Optional: Supervised CNN (`train_cnn_latent.py` / `eval_cnn_latent.py`)
Only relevant when both healthy and pathological labeled data are available. Not the primary mode.

## Data Contract

The pipeline reads from a CSV manifest at `$DATASET_LOCATION/manifest.csv`:

```
patient_id,study_id,path,label,split,patch_id,coordinates
```

- `label`: 0 = healthy, 1 = pathological (only for evaluation)
- `split`: `train`, `val`, or `test`
- `path`: relative to `$DATASET_LOCATION` or absolute; `.npz` (keys: `image`/`data`/`arr_0`) or `.npy`
- Patch shape: `D,H,W` or `1,D,H,W`; default patch size is 50×50×50

Patient-level split integrity is enforced: `datamodules/brain.py::validate_manifest()` raises if a `patient_id` appears in more than one split.

## Key Data Flow

```
manifest.csv
  → HeadCTDataset (datamodules/brain.py)
  → AnomalyDataSet (batchgenerators transforms via data_aug/bg_wrapper.py)
  → BrainDataModule (datamodules/brain_module.py)
  → Encoder (models/base.py)
  → Contrastive Lightning module (algo/base_algo/)
  → Latent vectors → GaussianMixtureOOD → threshold → pass/reject
```

## `step` Parameter

`BrainDataModule` and `get_brain_dataset` behavior changes based on `step`:

| `step` | Behavior |
|---|---|
| `pretext` | augmentations on, double-headed (two views), all train labels |
| `fitting_GMM` | no augmentation, only healthy (label=0) train records |
| `eval` / `test` | no augmentation, no shuffle |
| `train_cnn_latent` | no augmentation, all labels |
