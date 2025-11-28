import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW

from config import (
    DEVICE, RANDOM_SEED,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EMBED_DIM, HIDDEN_DIM, NUM_LAYERS,
    MAX_SEQ_LEN,
    LAMBDA_CLS, LAMBDA_TXT,
    VOCAB_PATH,
    BOS_TOKEN, EOS_TOKEN,
    NUM_LABELS, IU_CSV,
    LABEL_COLUMNS,
    SAVE_DIR,        
)
from vocab import Vocab
from datasets import make_iu_loaders, build_vocab_from_df
from model import MultiTaskModel
from metrics import compute_multilabel_metrics, compute_bleu, compute_rouge_l
from utils import seed_everything
from iu_prepare import prepare_iu_dataset


NEW_BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_multitask_balanced.pt")


def compute_pos_weights_iu(df: pd.DataFrame) -> torch.Tensor:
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


def evaluate_split(model, loader, vocab, bos_idx, eos_idx, text_max_len=96):

    model.eval()
    all_refs, all_hyps = [], []
    all_true, all_prob = [], []

    with torch.no_grad():
        for imgs, inp_ids, tgt_ids, label_vec, raw_texts in loader:
            imgs = imgs.to(DEVICE)
            label_vec = label_vec.to(DEVICE)
            inp_ids = inp_ids.to(DEVICE)


            seq_logits, cls_logits, conv_feat = model(imgs, inp_ids)


            all_true.append(label_vec.cpu().numpy())
            all_prob.append(cls_logits.cpu().numpy())


            gen_ids = model.generate(
                imgs,
                bos_idx=bos_idx,
                eos_idx=eos_idx,
                max_len=text_max_len,
                device=DEVICE,
            )
            for ref, hyp_ids in zip(raw_texts, gen_ids):
                hyp = vocab.decode(hyp_ids.cpu().tolist())
                all_refs.append(ref)
                all_hyps.append(hyp)

    y_true = np.concatenate(all_true, axis=0)
    y_prob = np.concatenate(all_prob, axis=0)
    cls_metrics = compute_multilabel_metrics(y_true, y_prob)

    bleu = compute_bleu(all_refs, all_hyps)
    rouge = compute_rouge_l(all_refs, all_hyps)

    return cls_metrics, bleu, rouge


def compute_mean_probs(model, loader):

    model.eval()
    all_probs = []

    with torch.no_grad():
        for imgs, inp_ids, tgt_ids, label_vec, _ in loader:
            imgs = imgs.to(DEVICE)
            img_emb, _ = model.encoder(imgs)
            logits = model.cls_head(img_emb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)  
    return all_probs.mean(axis=0)                  


def main():
    seed_everything(RANDOM_SEED)


    prepare_iu_dataset()
    if not os.path.exists(IU_CSV):
        raise FileNotFoundError(
            f"IU CSV not found at {IU_CSV} after prepare_iu_dataset(). "
            "Check iu_prepare.py and your Kaggle data placement."
        )

    iu_df = pd.read_csv(IU_CSV)

    vocab = build_vocab_from_df(iu_df, min_freq=2)
    if "<PAD>" not in vocab.stoi or vocab.stoi["<PAD>"] != 0:
        raise ValueError("PAD token must have index 0 in vocab.")
    vocab.save(VOCAB_PATH)

    pad_idx = vocab.stoi["<PAD>"]
    bos_idx = vocab.stoi[BOS_TOKEN]
    eos_idx = vocab.stoi[EOS_TOKEN]

    pos_weights = compute_pos_weights_iu(iu_df).to(DEVICE)
    print("[IU] pos_weights:", pos_weights)

    train_loader, val_loader, test_loader = make_iu_loaders(
        vocab=vocab,
        batch_size=BATCH_SIZE,
    )

    model = MultiTaskModel(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        pad_idx=pad_idx,
        num_labels=NUM_LABELS,
    ).to(DEVICE)

    seq_criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    cls_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_auc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for imgs, inp_ids, tgt_ids, label_vec, _ in train_loader:
            imgs = imgs.to(DEVICE)
            inp_ids = inp_ids.to(DEVICE)
            tgt_ids = tgt_ids.to(DEVICE)
            label_vec = label_vec.to(DEVICE)

            optimizer.zero_grad()

            seq_logits, cls_logits, conv_feat = model(imgs, inp_ids)

            B, T, V = seq_logits.size()
            seq_flat = seq_logits.view(B * T, V)
            tgt_flat = tgt_ids.view(B * T)

            loss_seq = seq_criterion(seq_flat, tgt_flat)
            loss_cls = cls_criterion(cls_logits, label_vec)

            loss = LAMBDA_CLS * loss_cls + LAMBDA_TXT * loss_seq
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        val_cls_metrics, val_bleu, val_rouge = evaluate_split(
            model,
            val_loader,
            vocab,
            bos_idx,
            eos_idx,
            text_max_len=MAX_SEQ_LEN,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_macroAUC={val_cls_metrics['macro_auc']:.4f} | "
            f"val_microF1={val_cls_metrics['micro_f1']:.4f} | "
            f"val_BLEU={val_bleu:.4f} | "
            f"val_ROUGE-L={val_rouge:.4f}"
        )

        if val_cls_metrics["macro_auc"] > best_val_auc:
            best_val_auc = val_cls_metrics["macro_auc"]
            os.makedirs(os.path.dirname(NEW_BEST_MODEL_PATH), exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_itos": vocab.itos,
                    "config": {
                        "embed_dim": EMBED_DIM,
                        "hidden_dim": HIDDEN_DIM,
                        "num_layers": NUM_LAYERS,
                        "pad_idx": pad_idx,
                        "num_labels": NUM_LABELS,
                    },
                },
                NEW_BEST_MODEL_PATH,
            )
            print(f"  -> New best balanced model saved to {NEW_BEST_MODEL_PATH}")

    print("\n[TEST] Loading best balanced model for final IU evaluation...")
    ckpt = torch.load(NEW_BEST_MODEL_PATH, map_location=DEVICE)

    vocab = Vocab.load(VOCAB_PATH)
    pad_idx = vocab.stoi["<PAD>"]
    bos_idx = vocab.stoi[BOS_TOKEN]
    eos_idx = vocab.stoi[EOS_TOKEN]

    conf = ckpt["config"]
    model = MultiTaskModel(
        vocab_size=len(vocab),
        embed_dim=conf["embed_dim"],
        hidden_dim=conf["hidden_dim"],
        num_layers=conf["num_layers"],
        pad_idx=conf["pad_idx"],
        num_labels=conf["num_labels"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, _, test_loader = make_iu_loaders(vocab=vocab, batch_size=BATCH_SIZE)

    test_cls_metrics, test_bleu, test_rouge = evaluate_split(
        model,
        test_loader,
        vocab,
        bos_idx,
        eos_idx,
        text_max_len=MAX_SEQ_LEN,
    )

    print("\n=== IU TEST RESULTS (bias-corrected) ===")
    print(
        f"macroAUC={test_cls_metrics['macro_auc']:.4f}, "
        f"microF1={test_cls_metrics['micro_f1']:.4f}, "
        f"macroF1={test_cls_metrics['macro_f1']:.4f}"
    )
    print(f"BLEU={test_bleu:.4f}, ROUGE-L={test_rouge:.4f}")

    mean_probs = compute_mean_probs(model, test_loader)
    print("\nMean predicted probability per label on IU TEST (balanced model):")
    for label, p in zip(LABEL_COLUMNS, mean_probs):
        print(f"{label:20s} {p:.3f}")

    print("\nDone. Use checkpoints/best_multitask_balanced.pt as your "
          "new, less-biased IU multitask model.")


if __name__ == "__main__":
    main()
