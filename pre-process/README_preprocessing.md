# Head CT Preprocessing

Подготовка данных строится вокруг CSV-манифеста.

## 1. Raw manifest

Создайте CSV с колонками:

```text
patient_id,study_id,path,label
```

`label`: `0` для здорового исследования, `1` для патологического.

`path` может указывать на `.npy`, `.npz`, `.nii`, `.nii.gz`, `.mha` или `.mhd`.

## 2. Patch extraction

```bash
uv sync --extra preprocess

uv run python pre-process/process_images_patches.py \
  --raw_manifest /absolute/path/raw_manifest.csv \
  --output_dir /absolute/path/preprocessed_head_ct \
  --patch_size 50 \
  --stride 50 \
  --clip_min -100 \
  --clip_max 300
```

Скрипт создаст:

```text
preprocessed_head_ct/
  patches/
    patient_study_0.npz
    ...
  manifest_unsplit.csv
```

## 3. Patient-level split

```bash
uv run python datamodules/select_patients.py \
  --input_manifest /absolute/path/preprocessed_head_ct/manifest_unsplit.csv \
  --output_manifest /absolute/path/preprocessed_head_ct/manifest.csv
```

`manifest.csv` используется всеми training/evaluation скриптами.

## 4. Validation

```bash
uv run python datamodules/analyse_patchdataset.py \
  --data_dir /absolute/path/preprocessed_head_ct \
  --manifest_name manifest.csv
```
