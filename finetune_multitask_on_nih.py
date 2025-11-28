import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score

from config import (
    DEVICE,
    DATA_ROOT,
    LABEL_COLUMNS,
    WEIGHT_DECAY,
    RANDOM_SEED,
)
from utils import seed_everything
from nih_prepare import build_nih_labels
from nih_dataset import make_nih_loaders
from model import MultiTaskModel            
from metrics import compute_multilabel_metrics


def print_epoch_progress(epoch: int, num_epochs: int):
    pct = int(epoch * 100 / num_epochs)
    bar_len = 30
    filled = int(bar_len * pct / 100)
    bar = "#" * filled + "-" * (bar_len - filled)
    print(f"[{bar}] {pct:3d}%  (epoch {epoch}/{num_epochs})")



def compute_pos_weights(df: pd.DataFrame):
    """
    Compute per-label pos_weight = N_neg / N_pos
    for BCEWithLogitsLoss (handles NIH class imbalance).
    """
    n = len(df)
    weights = []
    for col in LABEL_COLUMNS:
        pos = df[col].sum()
        neg = n - pos
        if pos <= 0:
            w = 1.0
        else:
            w = neg / float(pos)
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_raw(model, loader):
    """
    Return y_true, y_prob arrays for a loader.
    y_prob are raw logits (not passed through sigmoid yet).
    """
    model.eval()
    all_true, all_prob = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            img_emb, _ = model.encoder(imgs)
            logits = model.cls_head(img_emb)

            all_true.append(labels.cpu().numpy())
            all_prob.append(logits.cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_prob = np.concatenate(all_prob, axis=0)
    return y_true, y_prob



def main():

    print("DEBUG: starting finetune_multitask_on_nih.py")

    seed_everything(RANDOM_SEED)

    nih_csv = os.path.join(DATA_ROOT, "nih_labels.csv")
    if not os.path.exists(nih_csv):
        build_nih_labels()

    BATCH_SIZE = 32
    VAL_SIZE = 0.1
    TEST_SIZE = 0.1

    (
        train_loader,
        val_loader,
        test_loader,
        train_df,
        val_df,
        test_df,
    ) = make_nih_loaders(
        batch_size=BATCH_SIZE,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
    )

    pos_weights = compute_pos_weights(train_df).to(DEVICE)
    print("[NIH] pos_weights:", pos_weights)

    IU_CKPT_PATH = "checkpoints/best_multitask.pt"
    if not os.path.exists(IU_CKPT_PATH):
        raise FileNotFoundError(
            f"[ERROR] IU checkpoint not found at {IU_CKPT_PATH}. "
            "Train IU model first (train_multitask.py)."
        )

    print(f"[LOAD] Loading IU multitask checkpoint from: {IU_CKPT_PATH}")
    ckpt = torch.load(IU_CKPT_PATH, map_location=DEVICE)

    model_state = ckpt["model_state"]
    vocab_itos = ckpt["vocab_itos"]
    cfg = ckpt["config"] 

    model = MultiTaskModel(
        vocab_size=len(vocab_itos),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        pad_idx=cfg["pad_idx"],
        num_labels=cfg["num_labels"],
    ).to(DEVICE)

    model.load_state_dict(model_state)
    print("[LOAD] IU multitask weights loaded into MultiTaskModel.")

    params = [
        {"params": model.encoder.parameters(), "lr": 1e-5},
        {"params": model.cls_head.parameters(), "lr": 3e-5},
    ]

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = AdamW(params, weight_decay=WEIGHT_DECAY)

    NUM_EPOCHS = 10  
    best_val_auc = 0.0

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print_epoch_progress(epoch, NUM_EPOCHS)

        model.train()
        total_loss = 0.0

        num_batches = len(train_loader)
        print(f"[epoch {epoch}] will run {num_batches} batches this epoch")

        for batch_idx, (imgs, labels) in enumerate(train_loader, start=1):
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            img_emb, _ = model.encoder(imgs)
            logits = model.cls_head(img_emb)

            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            if batch_idx == 1 or batch_idx % 20 == 0 or batch_idx == num_batches:
                pct_epoch = batch_idx * 100 // num_batches
                print(
                    f"  [epoch {epoch}] batch {batch_idx}/{num_batches} "
                    f"({pct_epoch}%) loss={loss.item():.4f}"
                )

        avg_loss = total_loss / len(train_loader)

        y_true_val, y_prob_val = evaluate_raw(model, val_loader)
        val_metrics = compute_multilabel_metrics(y_true_val, y_prob_val)

        val_macro = val_metrics["macro_auc"]
        val_micro = val_metrics["micro_f1"]

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={avg_loss:.4f} | "
            f"val_macroAUC={val_macro:.4f} | "
            f"val_microF1={val_micro:.4f}"
        )

        if val_macro > best_val_auc:
            best_val_auc = val_macro

            JOINT_CKPT = "checkpoints/best_multitask_joint.pt"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_itos": vocab_itos,
                    "config": cfg,
                },
                JOINT_CKPT,
            )
            print(f"  -> New best joint IU+NIH multitask model saved to {JOINT_CKPT}")

    JOINT_CKPT = "checkpoints/best_multitask_joint.pt"
    print(f"\n[LOAD] Loading best joint model from: {JOINT_CKPT}")
    joint_ckpt = torch.load(JOINT_CKPT, map_location=DEVICE)

    model.load_state_dict(joint_ckpt["model_state"])
    model.eval()

    y_true_test, y_prob_test = evaluate_raw(model, test_loader)
    base_metrics = compute_multilabel_metrics(y_true_test, y_prob_test)

    y_true_val, y_prob_val = evaluate_raw(model, val_loader)
    best_thr = 0.5
    best_micro_f1 = -1.0
    for thr in np.linspace(0.1, 0.9, 17):
        y_pred_val = (1 / (1 + np.exp(-y_prob_val)) >= thr).astype(int)
        micro_f1 = f1_score(y_true_val.ravel(), y_pred_val.ravel())
        if micro_f1 > best_micro_f1:
            best_micro_f1 = micro_f1
            best_thr = thr

    print(f"\n[THRESHOLD] Best global threshold on NIH val = {best_thr:.2f}, "
          f"microF1={best_micro_f1:.4f}")

    y_pred_test_tuned = (1 / (1 + np.exp(-y_prob_test)) >= best_thr).astype(int)
    tuned_micro_f1 = f1_score(y_true_test.ravel(), y_pred_test_tuned.ravel())
    tuned_acc = accuracy_score(y_true_test.ravel(), y_pred_test_tuned.ravel())

    print("\n=== NIH TEST RESULTS (baseline threshold 0.5) with JOINT model ===")
    print(
        f"macroAUC={base_metrics['macro_auc']:.4f}, "
        f"microF1={base_metrics['micro_f1']:.4f}, "
        f"macroF1={base_metrics['macro_f1']:.4f}"
    )

    print("\n=== NIH TEST RESULTS (tuned global threshold) with JOINT model ===")
    print(
        f"microF1={tuned_micro_f1:.4f}, "
        f"label-wise-accuracy={tuned_acc:.4f}"
    )

    print("\nDone.")
    print("Use checkpoints/best_multitask_joint.pt as your FINAL model "
          "for both IU and NIH inference (classification + explanation).")


if __name__ == "__main__":
    main()
