import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split


def _stratify_or_none(labels):
    return labels if labels.nunique() > 1 else None


def create_patient_level_manifest(
    input_manifest,
    output_manifest,
    patient_col="patient_id",
    label_col="label",
    test_size=0.15,
    val_size=0.15,
    seed=42,
):
    df = pd.read_csv(input_manifest, dtype={patient_col: str})
    required = {patient_col, "path", label_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input manifest misses required columns: {sorted(missing)}")

    df = df.copy()
    df["patient_id"] = df[patient_col].astype(str)
    df["label"] = df[label_col].astype(int)
    if "study_id" not in df.columns:
        df["study_id"] = df["patient_id"]
    if "patch_id" not in df.columns:
        df["patch_id"] = range(len(df))

    patient_df = df[["patient_id", "label"]].drop_duplicates("patient_id")
    train_val_patients, test_patients = train_test_split(
        patient_df,
        test_size=test_size,
        stratify=_stratify_or_none(patient_df["label"]),
        random_state=seed,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_patients, val_patients = train_test_split(
        train_val_patients,
        test_size=relative_val_size,
        stratify=_stratify_or_none(train_val_patients["label"]),
        random_state=seed,
    )

    split_by_patient = {}
    split_by_patient.update({patient_id: "train" for patient_id in train_patients["patient_id"]})
    split_by_patient.update({patient_id: "val" for patient_id in val_patients["patient_id"]})
    split_by_patient.update({patient_id: "test" for patient_id in test_patients["patient_id"]})
    df["split"] = df["patient_id"].map(split_by_patient)

    os.makedirs(os.path.dirname(os.path.abspath(output_manifest)), exist_ok=True)
    keep_cols = ["patient_id", "study_id", "path", "label", "split", "patch_id"]
    optional_cols = [col for col in ("location", "coordinates") if col in df.columns]
    df[keep_cols + optional_cols].to_csv(output_manifest, index=False)

    summary = df.groupby(["split", "label"])["patient_id"].nunique().unstack(fill_value=0)
    print(summary)
    print(f"Saved: {output_manifest}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Create patient-level train/val/test split for head CT.")
    parser.add_argument("--input_manifest", required=True)
    parser.add_argument("--output_manifest", required=True)
    parser.add_argument("--patient_col", default="patient_id")
    parser.add_argument("--label_col", default="label")
    parser.add_argument("--test_size", default=0.15, type=float)
    parser.add_argument("--val_size", default=0.15, type=float)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    create_patient_level_manifest(**vars(args))


if __name__ == "__main__":
    main()
