import torch
import numpy as np

from config import DEVICE, LABEL_COLUMNS, BATCH_SIZE
from model import MultiTaskModel
from vocab import Vocab
from datasets import make_iu_loaders

CKPT_PATH = "checkpoints/best_multitask_balanced.pt"
VOCAB_PATH = "checkpoints/vocab.pkl"

def main():
    vocab = Vocab.load(VOCAB_PATH)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg = ckpt["config"]

    model = MultiTaskModel(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        pad_idx=cfg["pad_idx"],
        num_labels=cfg["num_labels"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _, _, test_loader = make_iu_loaders(vocab=vocab, batch_size=BATCH_SIZE)

    all_probs = []

    with torch.no_grad():
        for imgs, inp_ids, tgt_ids, label_vec, _ in test_loader:
            imgs = imgs.to(DEVICE)
            img_emb, _ = model.encoder(imgs)
            logits = model.cls_head(img_emb)
            probs = torch.sigmoid(logits).cpu().numpy() 
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)
    mean_probs = all_probs.mean(axis=0)

    print("Label order:", LABEL_COLUMNS)
    print("Mean predicted probability per label on IU test:")
    for label, p in zip(LABEL_COLUMNS, mean_probs):
        print(f"{label:20s} {p:.3f}")

if __name__ == "__main__":
    main()
