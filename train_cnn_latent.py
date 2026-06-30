import os
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.tensorboard import SummaryWriter

from datamodules.brain_module import BrainDataModule
from pyutils.parser import str2bool


class SmallHeadCTClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        return self.head(self.net(x).flatten(1))


def _batch_to_device(batch, device):
    data = batch["data"]
    if isinstance(data, (tuple, list)):
        data = data[0]
    data = data.float().to(device)
    if data.ndim == 4:
        data = data[:, None]
    labels = torch.as_tensor(batch["label"], dtype=torch.long, device=device).flatten()
    return data, labels


def _run_epoch(model, loader, device, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    probs, labels = [], []
    with torch.set_grad_enabled(is_train):
        for batch in loader:
            x, y = _batch_to_device(batch, device)
            if is_train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item())
            probs.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy().tolist())
            labels.extend(y.detach().cpu().numpy().tolist())
    metrics = compute_binary_metrics(labels, probs)
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def compute_binary_metrics(labels, probs):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "sensitivity": float(tp / max(1, tp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    if len(np.unique(labels)) == 2:
        metrics["auroc"] = float(roc_auc_score(labels, probs))
        metrics["auprc"] = float(average_precision_score(labels, probs))
    return metrics


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datamodule = BrainDataModule(batch_size=args.batch_size, step="eval", manifest_name=args.manifest_name)
    train_loader, val_loader = datamodule.train_dataloader()

    model = SmallHeadCTClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = args.output_dir
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(run_dir, "runs"))

    best_auroc = -1.0
    best_metrics = {}
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(model, train_loader, device, criterion, optimizer)
        val_metrics = _run_epoch(model, val_loader, device, criterion)
        scheduler.step()
        writer.add_scalar("loss/train", train_metrics["loss"], epoch)
        writer.add_scalar("loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("accuracy/val", val_metrics["accuracy"], epoch)
        if "auroc" in val_metrics:
            writer.add_scalar("auroc/val", val_metrics["auroc"], epoch)
        score = val_metrics.get("auroc", val_metrics["accuracy"])
        if score > best_auroc:
            best_auroc = score
            best_metrics = val_metrics
            torch.save({"epoch": epoch, "state_dict": model.state_dict(), "metrics": val_metrics}, os.path.join(run_dir, "checkpoints", "best_model.pt"))
        print(f"epoch={epoch} train_loss={train_metrics['loss']:.4f} val={val_metrics}")

    with open(os.path.join(run_dir, "best_metrics.yaml"), "w") as file:
        yaml.safe_dump(best_metrics, file)
    return best_metrics


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--manifest_name", default="manifest.csv")
    parser.add_argument("--output_dir", default="./logs/head_ct_classifier")
    parser.add_argument("--resave", type=str2bool, nargs="?", const=False, default=False)
    main(parser.parse_args())
