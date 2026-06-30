"""Supervised binary classifier — adapted CNN3D from BrainCT_gatekiper.

Architecture: CNN3D(in_channels=4) → AdaptiveAvgPool3d → Linear(512→1)
Input:  [B, 4, 128, 256, 256] uint8/255.0 (unified_npy format)
Output: sigmoid probability of pathology

Usage:
    python -m new_architechture.BrainCT_gatekiper.train_supervised

Checkpoints: /home/qamal/data/experiments/brain_ct_cnn3d/
"""
import os
import sys
import time
import signal
import logging
from datetime import datetime
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, roc_curve
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# CNN3D from BrainCT_gatekiper
sys.path.insert(0, os.path.dirname(__file__))
from models.base import CNN3D

# Dataset from v10.1 (handles our manifest format + /255.0 normalization)
from ml.gatekeeper.training.V10_efficiennetB0.dataset_gatekeeper_v8_9 import get_dataloaders

# ── Config ────────────────────────────────────────────────────────────────────

MANIFEST    = "/home/qamal/data/unified_npy/unified_manifest.csv"
CKPT_DIR    = "/home/qamal/data/experiments/brain_ct_cnn3d/checkpoints"
TB_DIR      = "/home/qamal/data/experiments/brain_ct_cnn3d/logs"

BATCH_SIZE      = 8
NUM_WORKERS     = 12
NUM_EPOCHS      = 100
LR              = 1e-4
WEIGHT_DECAY    = 1e-4
WARMUP_EPOCHS   = 5
SWA_START       = 80
TARGET_SPEC     = 0.95
LABEL_SMOOTHING = 0.05
EARLY_STOP_PAT  = 15

# CNN3D params — matched to input [4, 128, 256, 256]
CNN_IN_CH   = 4
CNN_OUT_CH  = 512   # z_dim / embedding size
CNN_FEAT    = 32    # base feature channels (32→64→128→512)

# ── Model ─────────────────────────────────────────────────────────────────────

class BrainCTClassifier(nn.Module):
    """CNN3D backbone + global pool + binary head."""

    def __init__(self):
        super().__init__()
        self.encoder = CNN3D(
            in_channels=CNN_IN_CH,
            out_channels=CNN_OUT_CH,
            num_feat=CNN_FEAT,
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.drop = nn.Dropout(p=0.4)
        self.head = nn.Linear(CNN_OUT_CH, 1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.constant_(self.head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)        # [B, 512, ~1, ~1, ~1]
        z = self.pool(z)           # [B, 512, 1, 1, 1]
        z = z.flatten(1)           # [B, 512]
        z = self.drop(z)
        return self.head(z)        # [B, 1]


# ── Loss ──────────────────────────────────────────────────────────────────────

class SmoothedBCE(nn.Module):
    def __init__(self, smoothing: float = 0.05):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets)


# ── Metrics ───────────────────────────────────────────────────────────────────

def threshold_at_spec(y_true, y_pred, target_spec: float) -> Tuple[float, float, float, bool]:
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.5, 0.5, False
    fpr, tpr, thr = roc_curve(y_true, y_pred)
    idx = np.where((1 - fpr) >= target_spec)[0]
    if len(idx) == 0:
        idx = [np.argmax(tpr[1:]) + 1]
    i = idx[np.argmax(tpr[idx])]
    return float(thr[i]), float(tpr[i]), float(1 - fpr[i]), True


# ── Shutdown ──────────────────────────────────────────────────────────────────

_stop = False

def _handler(sig, _):
    global _stop
    print("\n⚠️  Interrupted — finishing epoch...")
    _stop = True

signal.signal(signal.SIGINT, _handler)
signal.signal(signal.SIGTERM, _handler)


# ── Training ──────────────────────────────────────────────────────────────────

def run_epoch(model, loader, device, criterion, optimizer, desc):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_probs, all_labels = [], []

    with torch.set_grad_enabled(is_train):
        for batch in tqdm(loader, desc=desc, leave=False):
            x = batch["image"].float().to(device, non_blocking=True)
            y = batch["label"].float().to(device, non_blocking=True).unsqueeze(1)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            probs = torch.sigmoid(logits).detach().cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
            all_labels.extend(y.detach().cpu().numpy().flatten().tolist())

    y_np = np.array(all_labels)
    p_np = np.array(all_probs)
    auc = float(roc_auc_score(y_np, p_np)) if len(np.unique(y_np)) > 1 else 0.5
    return total_loss / max(len(loader), 1), auc, p_np, y_np


def train():
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(TB_DIR, exist_ok=True)

    # Logging
    log_file = os.path.join(CKPT_DIR, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)],
    )
    log = logging.getLogger()

    log.info("=" * 70)
    log.info("BrainCT CNN3D Supervised Classifier")
    log.info("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")
    if device.type == "cuda":
        log.info(f"GPU: {torch.cuda.get_device_name(0)} | {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    # Data
    log.info(f"Manifest: {MANIFEST}")
    train_loader, val_loader, _ = get_dataloaders(
        csv_path=MANIFEST,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        validate_csv_files=False,
        check_environment_resources=False,
    )
    log.info(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # Model
    model = BrainCTClassifier().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Params: {n_params:,}")

    # Verify output shape (eval mode — BN requires B≥2 in train mode)
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 4, 128, 256, 256).to(device)
        out = model(dummy)
        log.info(f"Output shape: {out.shape}  ✅")
    model.train()

    # Loss / optimizer / scheduler
    criterion = SmoothedBCE(LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[WARMUP_EPOCHS])

    swa_model = AveragedModel(model)
    swa_sched = SWALR(optimizer, swa_lr=5e-5, anneal_epochs=5)

    writer = SummaryWriter(TB_DIR)

    best_sens = 0.0
    best_epoch = 0
    no_improve = 0
    swa_started = False

    for epoch in range(1, NUM_EPOCHS + 1):
        if _stop:
            break
        t0 = time.time()

        train_loss, train_auc, _, _ = run_epoch(
            model, train_loader, device, criterion, optimizer,
            desc=f"E{epoch:03d} [Train]"
        )

        val_loss, val_auc, val_probs, val_labels = run_epoch(
            model, val_loader, device, criterion, None,
            desc=f"E{epoch:03d} [Val]  "
        )

        thr, sens, spec, ok = threshold_at_spec(val_labels, val_probs, TARGET_SPEC)

        # SWA
        if epoch >= SWA_START:
            swa_model.update_parameters(model)
            swa_sched.step()
            swa_started = True
        else:
            scheduler.step()

        elapsed = time.time() - t0
        swa_tag = " [SWA]" if swa_started else ""
        lr_now = optimizer.param_groups[0]["lr"]
        log.info(
            f"\nEpoch {epoch}/{NUM_EPOCHS}{swa_tag} ({elapsed:.0f}s) LR={lr_now:.2e}\n"
            f"  Train: AUC={train_auc:.4f}  Loss={train_loss:.4f}\n"
            f"  Val:   AUC={val_auc:.4f}  Loss={val_loss:.4f}"
            + (f"  Sens@{spec*100:.0f}%Spec={sens:.4f}  Thr={thr:.4f}" if ok else "")
        )

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("AUC",  {"train": train_auc,  "val": val_auc},  epoch)
        if ok:
            writer.add_scalar("Sensitivity", sens, epoch)

        # Checkpoint
        save_state = swa_model.module.state_dict() if swa_started else model.state_dict()
        ckpt = {
            "model_state_dict": save_state,
            "epoch": epoch,
            "val_auc": val_auc,
            "sensitivity": sens if ok else None,
            "threshold": thr if ok else None,
            "arch": "CNN3D-BrainCT",
        }

        # Always save last
        torch.save(ckpt, os.path.join(CKPT_DIR, "last_checkpoint.pth"))

        # Save best by sensitivity@spec
        if ok and sens > best_sens:
            best_sens = sens
            best_epoch = epoch
            no_improve = 0
            torch.save(ckpt, os.path.join(CKPT_DIR, "best_model.pth"))
            log.info(f"  🏆 NEW BEST  E{epoch}  Sens={sens:.4f}  AUC={val_auc:.4f}")
        else:
            no_improve += 1

        # Early stopping (only after SWA starts)
        if swa_started and no_improve >= EARLY_STOP_PAT:
            log.info(f"  🛑 Early stop at E{epoch} (no improvement for {EARLY_STOP_PAT} epochs)")
            break

    # Final SWA update
    if swa_started:
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        torch.save({"model_state_dict": swa_model.module.state_dict(), "arch": "CNN3D-BrainCT"},
                   os.path.join(CKPT_DIR, "swa_final.pth"))
        log.info("SWA model saved.")

    log.info(f"\nBest: E{best_epoch}  Sens={best_sens:.4f}")
    log.info(f"Checkpoints: {CKPT_DIR}")
    writer.close()


if __name__ == "__main__":
    train()
