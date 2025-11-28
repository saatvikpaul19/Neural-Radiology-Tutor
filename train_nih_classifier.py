
import os
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score

from config import (
    DEVICE, RANDOM_SEED,
    DATA_ROOT, LABEL_COLUMNS, NUM_LABELS,
    EMBED_DIM, WEIGHT_DECAY,
)
from utils import seed_everything
from nih_prepare import build_nih_labels
from nih_dataset import make_nih_loaders
from model import RadiologyEncoder        
from metrics import compute_multilabel_metrics

def print_epoch_progress(epoch: int, num_epochs: int):
    pct = int(epoch * 100 / num_epochs)
    bar_len = 30
    filled = int(bar_len * pct / 100)
    bar = "#" * filled + "-" * (bar_len - filled)
    print(f"[{bar}] {pct:3d}%  (epoch {epoch}/{num_epochs})")

class NIHClassifier(nn.Module):
    def __init__(self, embed_dim: int, num_labels: int):
        super().__init__()
        self.encoder = RadiologyEncoder(embed_dim)
        self.cls_head = nn.Linear(embed_dim, num_labels)

    def forward(self, images):
        img_emb, _ = self.encoder(images)
        logits = self.cls_head(img_emb)
        return logits


def compute_pos_weights(df: pd.DataFrame):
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
    model.eval()
    all_true, all_prob = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(imgs)
            all_true.append(labels.cpu().numpy())
            all_prob.append(logits.cpu().numpy())
    y_true = np.concatenate(all_true, axis=0)
    y_prob = np.concatenate(all_prob, axis=0)
    return y_true, y_prob


def main():
    seed_everything(RANDOM_SEED)

    nih_csv = os.path.join(DATA_ROOT, "nih_labels.csv")
    if not os.path.exists(nih_csv):
        build_nih_labels()

    BATCH_SIZE = 32
    VAL_SIZE = 0.1
    TEST_SIZE = 0.1

    (train_loader,
     val_loader,
     test_loader,
     train_df,
     val_df,
     test_df) = make_nih_loaders(
        batch_size=BATCH_SIZE,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
    )

    pos_weights = compute_pos_weights(train_df).to(DEVICE)
    print("[NIH] pos_weights:", pos_weights)

    model = NIHClassifier(embed_dim=EMBED_DIM, num_labels=NUM_LABELS).to(DEVICE)

    IU_CKPT_PATH = "checkpoints/best_multitask.pt"

    if os.path.exists(IU_CKPT_PATH):
        print(f"[TRANSFER] Loading IU multitask checkpoint from: {IU_CKPT_PATH}")
        ckpt = torch.load(IU_CKPT_PATH, map_location=DEVICE)
        mt_state = ckpt.get("model_state", ckpt)  

        enc_state_from_iu = {
            k.replace("encoder.", ""): v
            for k, v in mt_state.items()
            if k.startswith("encoder.")
        }

        nih_enc_state = model.encoder.state_dict()
        nih_enc_state.update(enc_state_from_iu)
        model.encoder.load_state_dict(nih_enc_state)
        print("[TRANSFER] Encoder initialized from IU model.")
    else:
        print(
            f"[TRANSFER] IU checkpoint not found at {IU_CKPT_PATH}. "
            "Training NIH encoder from ImageNet init instead."
        )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    params = [
        {"params": model.encoder.parameters(), "lr": 1e-5},
        {"params": model.cls_head.parameters(), "lr": 3e-5},
    ]
    optimizer = AdamW(params, weight_decay=WEIGHT_DECAY)

    NUM_EPOCHS = 20
    best_val_auc = 0.0

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        print_epoch_progress(epoch, NUM_EPOCHS)

        model.train()
        total_loss = 0.0

        for imgs, labels in train_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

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
            torch.save(model.state_dict(), "checkpoints/xray_class_weights.best.hdf5")
            print("  -> New best NIH classifier (from IU) saved.")

    best_model = NIHClassifier(embed_dim=EMBED_DIM, num_labels=NUM_LABELS).to(DEVICE)
    best_model.load_state_dict(
        torch.load("checkpoints/xray_class_weights.best.hdf5", map_location=DEVICE)
    )
    best_model.eval()

    y_true_val, y_prob_val = evaluate_raw(best_model, val_loader)

    best_thr = 0.5
    best_micro_f1 = -1.0
    for thr in np.linspace(0.1, 0.9, 17):
        y_pred_val = (1 / (1 + np.exp(-y_prob_val)) >= thr).astype(int)
        micro_f1 = f1_score(y_true_val.ravel(), y_pred_val.ravel())
        if micro_f1 > best_micro_f1:
            best_micro_f1 = micro_f1
            best_thr = thr

    print(f"\n[THRESHOLD] Best global threshold on val = {best_thr:.2f}, "
          f"microF1={best_micro_f1:.4f}")

    y_true_test, y_prob_test = evaluate_raw(best_model, test_loader)
    base_metrics = compute_multilabel_metrics(y_true_test, y_prob_test)

    y_pred_test_tuned = (1 / (1 + np.exp(-y_prob_test)) >= best_thr).astype(int)
    tuned_micro_f1 = f1_score(y_true_test.ravel(), y_pred_test_tuned.ravel())
    tuned_acc = accuracy_score(y_true_test.ravel(), y_pred_test_tuned.ravel())

    print("\n=== NIH TEST RESULTS (baseline threshold 0.5) ===")
    print(
        f"macroAUC={base_metrics['macro_auc']:.4f}, "
        f"microF1={base_metrics['micro_f1']:.4f}, "
        f"macroF1={base_metrics['macro_f1']:.4f}"
    )

    print("\n=== NIH TEST RESULTS (tuned global threshold) ===")
    print(
        f"microF1={tuned_micro_f1:.4f}, "
        f"label-wise-accuracy={tuned_acc:.4f}"
    )

    print("\nDone. IU model checkpoint is untouched and remains "
          "your backend for labels + explanation text.")
    print("This NIH classifier is your transfer-learning & generalizability experiment.")


if __name__ == "__main__":
    main()
