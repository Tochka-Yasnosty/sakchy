import os
from argparse import ArgumentParser

import lightning.pytorch as pl

from config.datasets.brain import get_brain_args
from datamodules.brain import get_brain_dataset, get_brain_dataset_eval, init_arg_dicts


brain_base_args = get_brain_args(mode="train")
datasets_common_args = brain_base_args["common_args"]
datasets_train_args = brain_base_args["trainset_args"]
datasets_val_args = brain_base_args["valset_args"]
datasets_val_ano_args = brain_base_args["valanoset_args"]
datasets_test_args = brain_base_args["testset_args"]


def get_brain_datasets(common_args=None, trainset_args=None, valset_args=None, valanoset_args=None, testset_args=None):
    common_args, trainset_args, valset_args, valanoset_args, testset_args = init_arg_dicts(
        common_args, trainset_args, valset_args, valanoset_args, testset_args
    )
    d_common_args = dict(**datasets_common_args)
    d_common_args.update(common_args)
    d_train_args = dict(**datasets_train_args)
    d_train_args.update(trainset_args)
    d_val_args = dict(**datasets_val_args)
    d_val_args.update(valset_args)
    d_val_ano_args = dict(**datasets_val_ano_args)
    d_val_ano_args.update(valanoset_args)
    d_test_args = dict(**datasets_test_args)
    d_test_args.update(testset_args)

    train_loader, val_loader = get_brain_dataset(**d_common_args, **d_train_args)
    val_ano_loader = get_brain_dataset(**d_common_args, **d_val_ano_args)[1]
    test_loader = get_brain_dataset_eval(**d_common_args, **d_test_args)
    return {"train": train_loader, "val": val_loader, "val-ano": val_ano_loader, "test": test_loader, "n_channels": 1}


class BrainDataModule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int = 8,
        double_headed: bool = False,
        patch_size=(1, 50, 50, 50),
        base_train="default",
        base_dir: list | None = None,
        mode="train",
        step="pretext",
        manifest_name="manifest.csv",
        max_patches: int | None = None,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.args = {
            "batch_size": batch_size,
            "double_headed": double_headed,
            "base_train": base_train,
            "patch_size": patch_size,
            "step": step,
            "manifest_name": manifest_name,
            "max_patches": max_patches,
        }
        self.common_args = dict(**datasets_common_args)
        self.common_args.update(**self.args)
        self.train_args = dict(**datasets_train_args)
        if base_dir:
            self.train_args["base_dir"] = base_dir
        self.val_args = dict(**datasets_val_args)
        if base_dir:
            self.val_args["base_dir"] = base_dir
        self.val_ano_args = dict(**datasets_val_ano_args)
        if base_dir:
            self.val_ano_args["base_dir"] = base_dir
        self.test_args = dict(**datasets_test_args)
        if base_dir:
            self.test_args["base_dir"] = base_dir

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        pass

    def train_dataloader(self):
        return get_brain_dataset(**self.common_args, **self.train_args)

    def val_dataloader(self):
        return get_brain_dataset(**self.common_args, **self.val_args)

    def test_dataloader(self):
        return get_brain_dataset_eval(**self.common_args, **self.test_args)

    def get_ano_loader(self):
        return self.test_dataloader()

    def get_brain_datasets(self):
        return get_brain_datasets(self.common_args, self.train_args, self.val_args, self.val_ano_args, self.test_args)

    @staticmethod
    def get_shape(**kwargs):
        return tuple(kwargs["target_size"])

    def get_workers_for_current_node(self) -> int:
        return min(8, os.cpu_count() or 8)

    @staticmethod
    def add_data_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument("--batch_size", default=8, type=int)
        parser.add_argument("--dataset", default="brain", type=str)
        parser.add_argument("--target_size", default=(1, 50, 50, 50), nargs=4, type=int)
        parser.add_argument("--patch_size", default=(1, 50, 50, 50), nargs=4, type=int)
        parser.add_argument("--base_train", default="default", type=str, choices=["default", "models_genesis"])
        parser.add_argument("--step", default="pretext", type=str, choices=["pretext", "fitting_GMM", "eval", "test", "train_cnn_latent"])
        parser.add_argument("--manifest_name", default="manifest.csv", type=str)
        parser.add_argument("--max_patches", default=None, type=int)
        parser.add_argument("--mask_type", default=None, type=str)
        parser.add_argument("--resume", type=str, default=None)
        parser.add_argument("--default_experiment", default="simclr", type=str, choices=["simclr", "nnclr"])
        return parser
