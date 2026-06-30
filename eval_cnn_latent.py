import os
from argparse import ArgumentParser

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from datamodules.brain_module import BrainDataModule
from train_cnn_latent import SmallHeadCTClassifier, _batch_to_device


def evaluate(checkpoint, manifest_name="manifest.csv", batch_size=8, output_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datamodule = BrainDataModule(batch_size=batch_size, step="eval", manifest_name=manifest_name)
    loader = datamodule.test_dataloader()
    model = SmallHeadCTClassifier().to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["state_dict"])
    model.eval()

    labels, probs, patients = [], [], []
    with torch.no_grad():
        for batch in loader:
            x, y = _batch_to_device(batch, device)
            logits = model(x)
            labels.extend(y.cpu().numpy().tolist())
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
            patients.extend([str(p) for p in batch["patient_name"]])

    df = {}
    labels_np = np.asarray(labels).astype(int)
    probs_np = np.asarray(probs).astype(float)
    preds = (probs_np >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels_np, preds, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "sensitivity": float(tp / max(1, tp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    if len(np.unique(labels_np)) == 2:
        metrics["auroc"] = float(roc_auc_score(labels_np, probs_np))
        metrics["auprc"] = float(average_precision_score(labels_np, probs_np))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "test_metrics.yaml"), "w") as file:
            yaml.safe_dump(metrics, file)
    print(metrics)
    return metrics


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest_name", default="manifest.csv")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    evaluate(**vars(args))
