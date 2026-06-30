import os
from argparse import ArgumentParser

import joblib
import numpy as np
import yaml
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from config.latent_model import filename, model_dicts, rel_save, suffix, tmp
from train_latent_gen import save_outputs


def binary_metrics(labels, scores):
    labels = np.asarray(labels).astype(int).reshape(-1)
    scores = np.asarray(scores).astype(float).reshape(-1)
    threshold = float(np.median(scores))
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    metrics = {
        "threshold": threshold,
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "sensitivity": float(tp / max(1, tp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    if len(np.unique(labels)) == 2:
        metrics["auroc"] = float(roc_auc_score(labels, scores))
        metrics["auprc"] = float(average_precision_score(labels, scores))
    return metrics


def healthy_gatekeeper_metrics(scores, threshold):
    scores = np.asarray(scores).astype(float).reshape(-1)
    rejected = scores > threshold
    return {
        "threshold": float(threshold),
        "healthy_samples": int(scores.size),
        "passed": int(np.sum(~rejected)),
        "rejected": int(np.sum(rejected)),
        "estimated_false_reject_rate": float(np.mean(rejected)) if scores.size else 0.0,
    }


def load_latent(path, split="valin"):
    loaded = np.load(os.path.join(path, tmp, split + suffix + ".npz"))
    labels = (loaded["labels"] != 0).astype(int)
    return loaded["latent"], labels


def evaluate(path, version=rel_save, resave=False):
    save_outputs(path, resave=resave, num_epoch=1)
    x_val, y_val = load_latent(path, split="valin")
    output = {}
    for model_dict in model_dicts:
        name_probe = model_dict["Model_cls"](**model_dict["model_kwargs"]).name
        model_path = os.path.join(path, version, name_probe, filename)
        if not os.path.exists(model_path):
            output[name_probe] = {"error": f"missing model: {model_path}"}
            continue
        model = joblib.load(model_path)
        scores = model.get_score(x_val)
        threshold_path = os.path.join(path, version, name_probe, "gatekeeper_threshold.yaml")
        if len(np.unique(y_val)) == 1 and np.unique(y_val)[0] == 0 and os.path.exists(threshold_path):
            with open(threshold_path) as file:
                threshold = yaml.safe_load(file)["threshold"]
            output[name_probe] = healthy_gatekeeper_metrics(scores, threshold)
        else:
            output[name_probe] = binary_metrics(y_val, scores)

    os.makedirs(os.path.join(path, version), exist_ok=True)
    with open(os.path.join(path, version, "latent_eval.yaml"), "w") as file:
        yaml.safe_dump(output, file)
    print(output)
    return output


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-p", "--path", required=True)
    parser.add_argument("--version", default=rel_save)
    parser.add_argument("--resave", action="store_true")
    args = parser.parse_args()
    evaluate(args.path, version=args.version, resave=args.resave)
