import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _load_volume(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    if path.endswith(".npz"):
        loaded = np.load(path)
        for key in ("image", "data", "arr_0"):
            if key in loaded:
                return loaded[key].astype(np.float32)
        raise KeyError(f"{path} must contain one of: image, data, arr_0")
    if path.endswith((".nii", ".nii.gz", ".mha", ".mhd")):
        try:
            import SimpleITK as sitk
        except ImportError as exc:
            raise ImportError("Install preprocess dependencies to read medical image files.") from exc
        image = sitk.ReadImage(path)
        return sitk.GetArrayFromImage(image).astype(np.float32)
    raise ValueError(f"Unsupported input format: {path}")


def normalize_head_ct(volume, clip_min=-100.0, clip_max=300.0):
    volume = np.clip(volume, clip_min, clip_max)
    return ((volume - clip_min) / (clip_max - clip_min) * 2.0 - 1.0).astype(np.float32)


def extract_patches(volume, patch_size=(50, 50, 50), stride=(50, 50, 50), min_nonzero_fraction=0.0):
    d, h, w = volume.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride
    patches = []
    for z in range(0, max(d - pd + 1, 1), sd):
        for y in range(0, max(h - ph + 1, 1), sh):
            for x in range(0, max(w - pw + 1, 1), sw):
                patch = volume[z:z + pd, y:y + ph, x:x + pw]
                padded = np.zeros(patch_size, dtype=np.float32)
                padded[: patch.shape[0], : patch.shape[1], : patch.shape[2]] = patch
                if min_nonzero_fraction > 0:
                    if np.count_nonzero(padded) / padded.size < min_nonzero_fraction:
                        continue
                patches.append((padded, (z, y, x)))
    return patches


def preprocess_from_manifest(
    raw_manifest,
    output_dir,
    patch_size=50,
    stride=50,
    clip_min=-100.0,
    clip_max=300.0,
    min_nonzero_fraction=0.0,
):
    df = pd.read_csv(raw_manifest, dtype={"patient_id": str, "study_id": str})
    required = {"patient_id", "path", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Raw manifest misses required columns: {sorted(missing)}")

    output_root = Path(output_dir)
    patch_root = output_root / "patches"
    patch_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for row in df.itertuples(index=False):
        patient_id = str(row.patient_id)
        study_id = str(getattr(row, "study_id", patient_id))
        label = int(row.label)
        volume = normalize_head_ct(_load_volume(str(row.path)), clip_min=clip_min, clip_max=clip_max)
        patches = extract_patches(
            volume,
            patch_size=(patch_size, patch_size, patch_size),
            stride=(stride, stride, stride),
            min_nonzero_fraction=min_nonzero_fraction,
        )
        for patch_idx, (patch, coords) in enumerate(patches):
            filename = f"{patient_id}_{study_id}_{patch_idx}.npz".replace(os.sep, "_")
            rel_path = os.path.join("patches", filename)
            np.savez_compressed(patch_root / filename, image=patch)
            rows.append(
                {
                    "patient_id": patient_id,
                    "study_id": study_id,
                    "path": rel_path,
                    "label": label,
                    "patch_id": patch_idx,
                    "coordinates": ",".join(map(str, coords)),
                }
            )

    out_manifest = output_root / "manifest_unsplit.csv"
    pd.DataFrame(rows).to_csv(out_manifest, index=False)
    print(f"Saved patches: {len(rows)}")
    print(f"Saved manifest: {out_manifest}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess head CT volumes into normalized 3D patches.")
    parser.add_argument("--raw_manifest", required=True, help="CSV with patient_id,path,label[,study_id].")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--patch_size", default=50, type=int)
    parser.add_argument("--stride", default=50, type=int)
    parser.add_argument("--clip_min", default=-100.0, type=float)
    parser.add_argument("--clip_max", default=300.0, type=float)
    parser.add_argument("--min_nonzero_fraction", default=0.0, type=float)
    args = parser.parse_args()
    preprocess_from_manifest(**vars(args))


if __name__ == "__main__":
    main()
