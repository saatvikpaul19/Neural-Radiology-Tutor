import os
import numpy as np
import matplotlib.pyplot as plt

import torch
from sklearn.metrics import (
    f1_score,
    roc_curve,
    auc,
    multilabel_confusion_matrix,
    classification_report,
)

from config import DEVICE, BATCH_SIZE, LABEL_COLUMNS
from vocab import Vocab
from datasets import make_iu_loaders
from model import MultiTaskModel

CKPT_PATH = os.path.join("checkpoints", "best_multitask_balanced.pt")
VOCAB_PATH = os.path.join("checkpoints", "vocab.pkl")
THR_PATH = os.path.join("checkpoints", "label_thresholds.npy")
FIG_DIR = "figures"


def load_model_and_vocab():
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at {CKPT_PATH}. "
            "Make sure best_multitask_balanced.pt exists in ./checkpoints/"
        )
    if not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(
            f"Vocab file not found at {VOCAB_PATH}. "
            "Make sure vocab.pkl exists in ./checkpoints/"
        )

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

    return model, vocab


def collect_logits_and_labels(model, loader):

    all_true = []
    all_logits = []

    model.eval()
    with torch.no_grad():
        for imgs, inp_ids, tgt_ids, label_vec, _ in loader:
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


def plot_roc_curves(y_true, y_prob, label_names, out_path):

    num_labels = y_true.shape[1]
    nrows, ncols = 4, 4 

    plt.figure(figsize=(12, 10))
    for i, name in enumerate(label_names):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)

        ax = plt.subplot(nrows, ncols, i + 1)
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("FPR", fontsize=7)
        ax.set_ylabel("TPR", fontsize=7)
        ax.legend(fontsize=6)
        ax.tick_params(axis="both", labelsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVE] ROC curves saved to {out_path}")


def plot_confusion_matrices(cm, label_names, out_dir):

    os.makedirs(out_dir, exist_ok=True)

    for i, name in enumerate(label_names):
        mat = cm[i] 

        plt.figure(figsize=(3, 3))
        plt.imshow(mat, interpolation="nearest")
        plt.title(name)
        plt.colorbar()
        tick_marks = np.arange(2)
        plt.xticks(tick_marks, ["Pred 0", "Pred 1"])
        plt.yticks(tick_marks, ["True 0", "True 1"])

        for (r, c), val in np.ndenumerate(mat):
            plt.text(
                c,
                r,
                int(val),
                ha="center",
                va="center",
                fontsize=10,
            )

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"cm_{name}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[SAVE] Confusion matrix saved to {out_path}")


def main():
    print("[INFO] Loading model & vocab...")
    model, vocab = load_model_and_vocab()

    print("[INFO] Building IU dataloaders...")

    _, _, test_loader = make_iu_loaders(vocab=vocab, batch_size=BATCH_SIZE)

    print("[INFO] Collecting predictions on IU TEST set...")
    y_true, y_prob = collect_logits_and_labels(model, test_loader)


    if not os.path.exists(THR_PATH):
        raise FileNotFoundError(
            f"Threshold file not found at {THR_PATH}. "
            "Run tune_thresholds.py first."
        )
    label_thresholds = np.load(THR_PATH)
    if label_thresholds.shape[0] != len(LABEL_COLUMNS):
        raise ValueError(
            f"Threshold array shape {label_thresholds.shape} does not match "
            f"number of labels {len(LABEL_COLUMNS)}"
        )


    y_pred = (y_prob >= label_thresholds[None, :]).astype(int)


    micro_f1 = f1_score(y_true.ravel(), y_pred.ravel())
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_label_f1 = f1_score(y_true, y_pred, average=None)

    print("\n=== IU TEST F1 SCORES (balanced model + tuned thresholds) ===")
    print(f"micro-F1 = {micro_f1:.4f}")
    print(f"macro-F1 = {macro_f1:.4f}")
    print("\nPer-label F1:")
    for name, f1 in zip(LABEL_COLUMNS, per_label_f1):
        print(f"{name:20s}  F1 = {f1:.4f}")


    print("\n=== Classification report (for reference) ===")
    print(classification_report(
        y_true,
        y_pred,
        target_names=LABEL_COLUMNS,
        zero_division=0,
    ))


    os.makedirs(FIG_DIR, exist_ok=True)
    roc_out = os.path.join(FIG_DIR, "iu_roc_curves.png")
    plot_roc_curves(y_true, y_prob, LABEL_COLUMNS, roc_out)


    cm = multilabel_confusion_matrix(y_true, y_pred)
    cm_dir = os.path.join(FIG_DIR, "confusion_matrices")
    plot_confusion_matrices(cm, LABEL_COLUMNS, cm_dir)

    print("\n[DONE] Metrics & plots computed.")
    print(f"- ROC curves: {roc_out}")
    print(f"- Confusion matrices: {cm_dir}")


if __name__ == "__main__":
    main()
