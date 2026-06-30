import os
from argparse import ArgumentParser

import numpy as np
import torch
import yaml

from algo.model import extract_latents, load_best_model
from config.latent_model import filename, model_dicts, rel_save, suffix, tmp
from datamodules.brain_module import BrainDataModule
from latent_gen.ood_model import Abstract_OOD
from pyutils.parser import str2bool


parser = ArgumentParser()
parser.add_argument("-p", "--path", type=str, required=True)
parser.add_argument("--num_epoch", type=int, default=1)
parser.add_argument("--resave", type=str2bool, nargs="?", const=False, default=False)
parser.add_argument("--target_specificity", type=float, default=0.95)


def fit_model(model: Abstract_OOD, x, y, save_path, mode="Train"):
    model.fit(x, y)
    model.setup(x, y, mode=mode)
    model.save_model(save_path, filename=filename)
    return model


def init_model(model_dict, n_feat, path, rel_save=None):
    if rel_save is not None:
        rel_save = os.path.join(path, rel_save)
        os.makedirs(rel_save, exist_ok=True)
    model_dict["model_kwargs"].update(dict(n_features=n_feat, input_shape=n_feat, path=path))
    model = model_dict["Model_cls"](**model_dict["model_kwargs"])
    save_path = os.path.join(rel_save, model.name)
    os.makedirs(save_path, exist_ok=True)
    return model, save_path


def save_gatekeeper_threshold(model, x_val, save_path, target_specificity=0.95):
    scores = model.get_score(x_val)
    threshold = float(np.quantile(scores, target_specificity))
    false_reject_rate = float(np.mean(scores > threshold))
    payload = {
        "threshold": threshold,
        "target_specificity": float(target_specificity),
        "estimated_false_reject_rate_on_validation_healthy": false_reject_rate,
        "decision_rule": "pass_if_score_less_or_equal_threshold",
    }
    with open(os.path.join(save_path, "gatekeeper_threshold.yaml"), "w") as file:
        yaml.safe_dump(payload, file)
    return payload


def save_outputs(path, resave=False, num_epoch=1, get_slice_idx=False):
    tmp_dir = os.path.join(path, tmp)
    keys = ["Train", "Valin"]
    expected = [os.path.join(tmp_dir, key.lower() + suffix + ".npz") for key in keys]
    if all(os.path.exists(file) for file in expected) and not resave:
        return

    experiment, _ = load_best_model(path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    experiment = experiment.to(device)
    datamodule = BrainDataModule(mode="fit", batch_size=8, step="fitting_GMM")
    train_loader, val_loader = datamodule.train_dataloader()
    loader_dict = {"Train": train_loader, "Valin": val_loader}

    data_dict = {}
    for key, loader in loader_dict.items():
        epochs = num_epoch if key == "Train" else 1
        data_dict[key] = extract_latents(experiment, loader, num_epoch=epochs)

    os.makedirs(tmp_dir, exist_ok=True)
    for key, values in data_dict.items():
        np.savez_compressed(os.path.join(tmp_dir, key.lower() + suffix), **values)


def load_tmp_data(path, mode="val", get_slice=False):
    loaded = np.load(os.path.join(path, tmp, mode + suffix + ".npz"))
    if get_slice:
        return loaded["latent"], loaded["labels"], loaded["slice_idxs"]
    return loaded["latent"], loaded["labels"], None


def load_outputs(path, healthy_class=0):
    x, y = {}, {}
    x["Train"], y["Train"], _ = load_tmp_data(path, mode="train")
    x["Valin"], y["Valin"], _ = load_tmp_data(path, mode="valin")
    for key in y:
        y[key] = (y[key] != healthy_class).astype(int)
    return x, y


def main(path, resave=False, num_epoch=1, target_specificity=0.95):
    save_outputs(path, get_slice_idx=False, resave=resave, num_epoch=num_epoch)
    x, y = load_outputs(path)
    n_feat = x["Train"].shape[1]
    for model_dict in model_dicts:
        model, save_path = init_model(model_dict, n_feat, path, rel_save=rel_save)
        fit_model(model, x, y, save_path)
        val_healthy_mask = y["Valin"].reshape(-1) == 0
        x_val_healthy = x["Valin"][val_healthy_mask] if np.any(val_healthy_mask) else x["Valin"]
        threshold = save_gatekeeper_threshold(model, x_val_healthy, save_path, target_specificity=target_specificity)
        print(f"{model.name}: {threshold}")


if __name__ == "__main__":
    args = parser.parse_args()
    main(args.path, resave=args.resave, num_epoch=args.num_epoch, target_specificity=args.target_specificity)
