import numpy as np
import pytest
from datamodules.brain import HeadCTDataset, HeadCTRecord, load_manifest, validate_manifest

MINIMAL_CSV = (
    "patient_id,study_id,path,label,split,patch_id,coordinates\n"
    'p001,s001,dummy.npz,0,train,0,"0,0,0"\n'
)


def test_load_manifest_valid(tmp_path):
    (tmp_path / "manifest.csv").write_text(MINIMAL_CSV)
    df = load_manifest(tmp_path)
    assert not df.empty
    for col in ("patient_id", "path", "label", "split"):
        assert col in df.columns


def test_load_manifest_missing_columns(tmp_path):
    (tmp_path / "manifest.csv").write_text(
        "patient_id,study_id,path,split\np001,s001,dummy.npz,train\n"
    )
    with pytest.raises(ValueError):
        load_manifest(tmp_path)


def test_validate_manifest_split_leakage(tmp_path):
    csv = (
        "patient_id,study_id,path,label,split,patch_id,coordinates\n"
        'p001,s001,dummy.npz,0,train,0,"0,0,0"\n'
        'p001,s002,dummy2.npz,0,val,1,"0,0,0"\n'
    )
    (tmp_path / "manifest.csv").write_text(csv)
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest(tmp_path)


def test_head_ct_dataset_loads_npz(tmp_path):
    npz_path = tmp_path / "patch.npz"
    image = np.random.randn(50, 50, 50).astype(np.float32)
    np.savez(str(npz_path), image=image)
    record = HeadCTRecord(
        patient_id="p001",
        study_id="s001",
        path=str(npz_path),
        label=0,
        split="train",
        patch_id="0",
        location=0,
        coordinates=(0, 0, 0),
    )
    dataset = HeadCTDataset(base_dir=str(tmp_path), records=[record])
    item = dataset[0]
    assert item["data"].shape == (50, 50, 50)
    assert int(item["label"]) == 0


def test_head_ct_dataset_rejects_invalid_shape(tmp_path):
    npz_path = tmp_path / "bad_patch.npz"
    image = np.random.randn(2, 50, 50, 50).astype(np.float32)
    np.savez(str(npz_path), image=image)
    record = HeadCTRecord(
        patient_id="p001",
        study_id="s001",
        path=str(npz_path),
        label=0,
        split="train",
        patch_id="0",
        location=0,
        coordinates=(0, 0, 0),
    )
    dataset = HeadCTDataset(base_dir=str(tmp_path), records=[record])
    with pytest.raises(ValueError):
        dataset[0]
