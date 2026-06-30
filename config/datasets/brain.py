import os
from copy import deepcopy

from config.paths import glob_conf


data_dir = glob_conf["datapath"]


datasets_common_args = {
    "batch_size": 8,
    "patch_size": (1, 50, 50, 50),
    "elastic_deform": False,
    "rnd_crop": True,
    "rotate": True,
    "num_threads_in_multithreaded": 4,
    "double_headed": False,
    "base_train": "default",
    "manifest_name": "manifest.csv",
}

datasets_train_args = {
    "base_dir": [data_dir],
    "mode": "train",
    "num_processes": 4,
}

datasets_val_args = {
    "base_dir": [data_dir],
    "mode": "val",
    "num_processes": 2,
    "do_reshuffle": False,
}

datasets_val_ano_args = {
    "base_dir": [data_dir],
    "mode": "val",
    "num_processes": 2,
    "do_reshuffle": False,
}

datasets_test_args = {
    "base_dir": [data_dir],
    "mode": "test",
    "num_processes": 2,
    "do_reshuffle": False,
}

eval_loader_args = {
    "brain_ct_test": {
        "base_dir": [data_dir],
        "mode": "test",
        "num_processes": 2,
        "do_reshuffle": False,
        "step": "eval",
    }
}

train_eval = {"mode": "val"}


def get_brain_args(mode="eval", data_type="default", cond=False):
    d_common = deepcopy(datasets_common_args)
    d_train = deepcopy(datasets_train_args)
    d_val = deepcopy(datasets_val_args)
    d_val_ano = deepcopy(datasets_val_ano_args)
    d_test = deepcopy(datasets_test_args)

    if mode == "eval":
        d_train.update(train_eval)
    elif mode != "train":
        raise NotImplementedError(f"Unknown mode: {mode}")

    return {
        "common_args": d_common,
        "trainset_args": d_train,
        "valset_args": d_val,
        "valanoset_args": d_val_ano,
        "testset_args": d_test,
    }


def manifest_path(base_dir=None, manifest_name="manifest.csv"):
    root = data_dir if base_dir is None else base_dir[0]
    return os.path.join(root, manifest_name)
