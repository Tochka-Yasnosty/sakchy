import os
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
from batchgenerators.utilities.data_splitting import get_split_deterministic
from torch.utils.data import DataLoader, Dataset

from data_aug.bg_wrapper import get_simclr_pipeline_transform


REQUIRED_MANIFEST_COLUMNS = {"patient_id", "path", "label", "split"}


def init_arg_dicts(*args):
    args = list(args)
    for i, arg in enumerate(args):
        if arg is None:
            args[i] = {}
    return args


@dataclass(frozen=True)
class HeadCTRecord:
    patient_id: str
    study_id: str
    path: str
    label: int
    split: str
    patch_id: str
    location: int
    coordinates: tuple[int, int, int]


def _as_tuple3(value) -> tuple[int, int, int]:
    if isinstance(value, str):
        cleaned = value.strip().replace("[", "").replace("]", "").replace("(", "").replace(")", "")
        parts = [p for p in cleaned.replace(";", ",").split(",") if p.strip()]
        if len(parts) >= 3:
            return tuple(int(float(p)) for p in parts[:3])
    if isinstance(value, Iterable) and not isinstance(value, (bytes, str)):
        parts = list(value)
        if len(parts) >= 3:
            return tuple(int(float(p)) for p in parts[:3])
    return (0, 0, 0)


def load_manifest(base_dir, manifest_name: str = "manifest.csv") -> pd.DataFrame:
    """Reads and validates a patch manifest CSV from the dataset root directory.

    Args:
        base_dir: Path (or list of paths) to the dataset root containing manifest.csv.
        manifest_name: Name of the manifest file relative to base_dir.

    Returns:
        DataFrame with at least columns: patient_id, study_id, path, label, split,
        patch_id. Labels are cast to int, splits to lowercase str.

    Raises:
        FileNotFoundError: If the manifest file does not exist.
        ValueError: If required columns are missing or labels are not in {0, 1}.
    """
    root = base_dir[0] if isinstance(base_dir, (list, tuple)) else base_dir
    manifest_file = os.path.join(root, manifest_name)
    if not os.path.exists(manifest_file):
        raise FileNotFoundError(
            f"Manifest not found: {manifest_file}. Expected CSV columns: "
            "patient_id, study_id, path, label, split."
        )

    df = pd.read_csv(manifest_file, dtype={"patient_id": str, "study_id": str, "patch_id": str})
    missing = REQUIRED_MANIFEST_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest_file} misses required columns: {sorted(missing)}")

    df = df.copy()
    df["study_id"] = df.get("study_id", df["patient_id"]).fillna(df["patient_id"]).astype(str)
    df["patch_id"] = df.get("patch_id", np.arange(len(df))).fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["split"] = df["split"].astype(str).str.lower()
    df["path"] = df["path"].astype(str)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Only binary labels are supported: 0=healthy, 1=pathological.")

    return df


def validate_manifest(base_dir, manifest_name: str = "manifest.csv") -> dict:
    """Validates patient-level split integrity and file presence in the manifest.

    Args:
        base_dir: Path (or list of paths) to the dataset root.
        manifest_name: Name of the manifest file relative to base_dir.

    Returns:
        Summary dict with keys 'rows', 'patients', 'by_split', 'by_label'.

    Raises:
        ValueError: If any patient_id appears in more than one split (leakage).
        FileNotFoundError: If image files listed in the manifest are missing.
    """
    df = load_manifest(base_dir, manifest_name)
    patient_splits = df.groupby("patient_id")["split"].nunique()
    leaking_patients = patient_splits[patient_splits > 1]
    if not leaking_patients.empty:
        raise ValueError(
            "Patient-level split leakage detected for patient_id values: "
            f"{leaking_patients.index.tolist()[:20]}"
        )

    missing_files = []
    root = base_dir[0] if isinstance(base_dir, (list, tuple)) else base_dir
    for rel_path in df["path"].tolist():
        if not os.path.exists(rel_path) and not os.path.exists(os.path.join(root, rel_path)):
            missing_files.append(rel_path)
    if missing_files:
        raise FileNotFoundError(f"Missing image files listed in manifest: {missing_files[:20]}")

    return {
        "rows": int(len(df)),
        "patients": int(df["patient_id"].nunique()),
        "by_split": df.groupby("split")["patient_id"].nunique().to_dict(),
        "by_label": df.groupby("label")["patient_id"].nunique().to_dict(),
    }


class WrappedDataset(Dataset):
    def __init__(self, dataset, transforms, add_dim=True):
        self.transforms = transforms
        self.dataset = dataset
        self.add_dim = add_dim

    def __getitem__(self, index):
        item = self.dataset[index]
        if len(item["data"].shape) == 3:
            item = self.add_dimension(item)
            item = self.add_dimension(item)
        elif len(item["data"].shape) == 4:
            item = self.add_dimension(item)
        item = self.transforms(**item)
        return self.remove_dimension(item)

    def add_dimension(self, item):
        if self.add_dim and isinstance(item, dict):
            for key, value in item.items():
                if isinstance(value, np.ndarray) or torch.is_tensor(value):
                    item[key] = value[None]
        return item

    def remove_dimension(self, item):
        if self.add_dim and isinstance(item, dict):
            for key, value in item.items():
                if isinstance(value, tuple):
                    item[key] = tuple(data[0] for data in value)
                elif isinstance(value, np.ndarray) or torch.is_tensor(value):
                    item[key] = value[0]
        return item

    def __len__(self):
        return len(self.dataset)


class AnomalyDataSet:
    def __init__(
        self,
        data_loader,
        transforms,
        batch_size=8,
        num_processes=4,
        pin_memory=False,
        drop_last=False,
        do_reshuffle=True,
    ):
        self.data_loader = data_loader
        self.batch_size = batch_size
        self.transforms = transforms
        self.generator = DataLoader(
            WrappedDataset(data_loader, transforms),
            batch_size=batch_size,
            shuffle=do_reshuffle,
            num_workers=num_processes,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )

    def __len__(self):
        return len(self.data_loader) // self.batch_size

    def __iter__(self):
        return iter(self.generator)

    def __getitem__(self, index):
        item = self.data_loader[index]
        return self.transforms(**item)


class HeadCTDataset(Dataset):
    def __init__(self, base_dir, records: list[HeadCTRecord], n_items: Optional[int] = None):
        self.base_dir = base_dir[0] if isinstance(base_dir, (list, tuple)) else base_dir
        self.records = records
        self.n_items = len(records) if n_items is None else int(n_items)
        if not self.records:
            raise ValueError("No Head CT records selected for this split.")

    def __len__(self):
        return self.n_items

    def _resolve_path(self, path):
        return path if os.path.exists(path) else os.path.join(self.base_dir, path)

    def _load_image(self, path):
        if path.endswith(".npz"):
            loaded = np.load(path, allow_pickle=False)
            for key in ("image", "data", "arr_0"):
                if key in loaded:
                    return loaded[key].astype(np.float32)
            raise KeyError(f"{path} must contain one of: image, data, arr_0")
        if path.endswith(".npy"):
            return np.load(path).astype(np.float32)
        raise ValueError(f"Unsupported file format for {path}; use .npz or .npy")

    def __getitem__(self, item: int) -> dict:
        """Loads a single patch and its metadata by index.

        Args:
            item: Index into the dataset (wraps around via modulo).

        Returns:
            Dict with keys: 'data' (float32 ndarray D×H×W), 'label' (int64),
            'patient_name', 'study_id', 'patch_num', 'metadata'.

        Raises:
            ValueError: If the loaded image has an unsupported shape.
            KeyError: If the .npz file lacks any of the expected array keys.
        """
        record = self.records[item % len(self.records)]
        image = self._load_image(self._resolve_path(record.path))
        if image.ndim == 3:
            data = image
        elif image.ndim == 4 and image.shape[0] == 1:
            data = image[0]
        else:
            raise ValueError(f"Expected image shape D,H,W or 1,D,H,W for {record.path}, got {image.shape}")

        return {
            "data": data.astype(np.float32),
            "label": np.asarray(record.label, dtype=np.int64),
            "patient_name": record.patient_id,
            "study_id": record.study_id,
            "patch_num": np.asarray(int(record.patch_id) if record.patch_id.isdigit() else item, dtype=np.int64),
            "metadata": {
                "location": np.asarray(record.location, dtype=np.int64),
                "coordinates": np.asarray(record.coordinates, dtype=np.int64),
                "patch_id": record.patch_id,
                "split": record.split,
            },
        }


def _records_from_manifest(df, root, split):
    selected = df[df["split"].eq(split)].copy()
    records = []
    for row in selected.itertuples(index=False):
        records.append(
            HeadCTRecord(
                patient_id=str(row.patient_id),
                study_id=str(row.study_id),
                path=str(row.path),
                label=int(row.label),
                split=str(row.split),
                patch_id=str(row.patch_id),
                location=int(getattr(row, "location", 0)) if "location" in selected.columns else 0,
                coordinates=_as_tuple3(getattr(row, "coordinates", (0, 0, 0))) if "coordinates" in selected.columns else (0, 0, 0),
            )
        )
    return records


def _split_records_from_unlabeled_folder(base_dir):
    root = base_dir[0] if isinstance(base_dir, (list, tuple)) else base_dir
    files = sorted(
        os.path.relpath(os.path.join(dirpath, filename), root)
        for dirpath, _, filenames in os.walk(root)
        for filename in filenames
        if filename.endswith((".npz", ".npy"))
    )
    if not files:
        raise FileNotFoundError(f"No .npz/.npy files found in {root}")
    patients = np.asarray([os.path.splitext(os.path.basename(path))[0].split("_")[0] for path in files])
    train_pat, val_pat = get_split_deterministic(np.unique(patients), fold=0, num_splits=5, random_state=12345)
    records = {"train": [], "val": [], "test": []}
    for idx, path in enumerate(files):
        patient_id = patients[idx]
        split = "train" if patient_id in train_pat else "val"
        records[split].append(
            HeadCTRecord(patient_id, patient_id, path, 0, split, str(idx), 0, (0, 0, 0))
        )
    records["test"] = records["val"]
    return records


def _select_records(base_dir, mode, manifest_name):
    try:
        df = load_manifest(base_dir, manifest_name)
        records = {split: _records_from_manifest(df, base_dir[0], split) for split in ("train", "val", "test")}
        if not records["test"]:
            records["test"] = records["val"]
        return records
    except FileNotFoundError:
        if mode in {"train", "fit"}:
            return _split_records_from_unlabeled_folder(base_dir)
        raise


def get_brain_dataset(
    base_dir,
    mode="train",
    batch_size=8,
    n_items=None,
    pin_memory=False,
    num_processes=4,
    drop_last=False,
    do_reshuffle=True,
    step="pretext",
    patch_size=(1, 50, 50, 50),
    elastic_deform=False,
    rnd_crop=True,
    rotate=True,
    base_train="default",
    double_headed=False,
    manifest_name="manifest.csv",
    **_,
):
    records = _select_records(base_dir, mode, manifest_name)
    if step in {"fitting_GMM", "latent_fit"}:
        train_records = [record for record in records["train"] if record.label == 0]
    else:
        train_records = records["train"]
    val_records = records["val"]

    if step == "pretext":
        double_headed = True
    if step in {"fitting_GMM", "train_cnn_latent"}:
        mode = "fit"

    transforms = get_simclr_pipeline_transform(
        mode,
        patch_size,
        rnd_crop=rnd_crop,
        elastic_deform=elastic_deform,
        rotate=rotate,
        base_train=base_train,
        double_headed=double_headed,
    )

    train_dataset = HeadCTDataset(base_dir, train_records, n_items=n_items)
    val_dataset = HeadCTDataset(base_dir, val_records, n_items=n_items)
    return (
        AnomalyDataSet(train_dataset, transforms, batch_size, num_processes, pin_memory, drop_last, do_reshuffle),
        AnomalyDataSet(val_dataset, transforms, batch_size, num_processes, pin_memory, drop_last, False),
    )


def get_brain_dataset_eval(
    base_dir,
    mode="test",
    batch_size=8,
    n_items=None,
    pin_memory=False,
    num_processes=2,
    drop_last=False,
    do_reshuffle=False,
    patch_size=(1, 50, 50, 50),
    elastic_deform=False,
    rnd_crop=False,
    rotate=False,
    base_train="default",
    double_headed=False,
    manifest_name="manifest.csv",
    **_,
):
    records = _select_records(base_dir, mode, manifest_name)
    split = "test" if records["test"] else "val"
    dataset = HeadCTDataset(base_dir, records[split], n_items=n_items)
    transforms = get_simclr_pipeline_transform(
        "fit",
        patch_size,
        rnd_crop=rnd_crop,
        elastic_deform=elastic_deform,
        rotate=rotate,
        base_train=base_train,
        double_headed=double_headed,
    )
    return AnomalyDataSet(dataset, transforms, batch_size, num_processes, pin_memory, drop_last, do_reshuffle)
