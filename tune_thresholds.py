import os
import numpy as np
import torch
from sklearn.metrics import f1_score

from config import (
    DEVICE,
    BATCH_SIZE,
    LABEL_COLUMNS,
    RANDOM_SEED,
    VOCAB_PATH,
)
from vocab import Vocab
from datasets import make_iu_loaders
from model import MultiTaskModel
from utils import seed_everything

CKPT_PATH = "checkpoints/best_multitask_balanced.pt"
THRESHOLDS_PATH = "checkpoints/label_thresholds.npy"


def collect_val_logits(model, val_loader):
    model.eval()
    all_true = []
    all_logits = []

    with torch.no_grad():
        for batch in val_loader:
            imgs, inp_ids, tgt_ids, label_vec, _ = batch

            imgs = imgs.to(DEVICE)
            label_vec = label_vec.to(DEVICE)
            img_emb, _ = model.encoder(imgs)
            logits = model.cls_head(img_emb)

            all_true.append(label_vec.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_logits = np.concatenate(all_logits, axis=0)
    y_prob = 1.0 / (1.0 + np.exp(-y_logits)) 
    return y_true, y_prob


def main():
    seed_everything(RANDOM_SEED)

    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at {CKPT_PATH}. "
            "Train balanced model first with train_multitask_balanced.py."
        )

    print(f"[LOAD] balanced IU model from: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg = ckpt["config"]
    vocab = Vocab.load(VOCAB_PATH)
    pad_idx = vocab.stoi["<PAD>"]

    model = MultiTaskModel(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        pad_idx=pad_idx,
        num_labels=cfg["num_labels"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, val_loader, _ = make_iu_loaders(vocab=vocab, batch_size=BATCH_SIZE)

    print("[VAL] collecting logits on IU validation set...")
    y_true, y_prob = collect_val_logits(model, val_loader)
    num_labels = y_true.shape[1]
    assert num_labels == len(LABEL_COLUMNS)

    thresholds = np.zeros(num_labels, dtype=np.float32)

    print("\n[THRESHOLD TUNING] Per-label best F1 thresholds on IU val:")
    for j in range(num_labels):
        best_t = 0.5
        best_f1 = -1.0

        for t in np.linspace(0.1, 0.9, 17):
            y_pred_j = (y_prob[:, j] >= t).astype(int)
            f1 = f1_score(y_true[:, j], y_pred_j, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t

        thresholds[j] = best_t
        print(f"{LABEL_COLUMNS[j]:<20} best_thr={best_t:.2f}  best_F1={best_f1:.3f}")

    os.makedirs("checkpoints", exist_ok=True)
    np.save(THRESHOLDS_PATH, thresholds)
    print(f"\nSaved thresholds to {THRESHOLDS_PATH}")
    print("Threshold array:", thresholds)


if __name__ == "__main__":
    main()
