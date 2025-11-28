import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms
import streamlit as st

from model import MultiTaskModel
from vocab import Vocab

LABEL_COLUMNS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CKPT_PATH = os.path.join("checkpoints", "best_multitask_balanced.pt")
VOCAB_PATH = os.path.join("checkpoints", "vocab.pkl")
THRESHOLDS_PATH = os.path.join("checkpoints", "label_thresholds.npy")

BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

@st.cache_resource
def load_model_vocab_thresholds():
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found at {CKPT_PATH}. "
            "Make sure best_multitask_balanced.pt is in ./checkpoints/"
        )
    if not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(
            f"Vocab file not found at {VOCAB_PATH}. "
            "Make sure vocab.pkl is in ./checkpoints/"
        )
    if not os.path.exists(THRESHOLDS_PATH):
        raise FileNotFoundError(
            f"Threshold file not found at {THRESHOLDS_PATH}. "
            "Run tune_thresholds.py and copy label_thresholds.npy into ./checkpoints/"
        )

    st.write("Loading model & vocab once (cached)...")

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

    thresholds = np.load(THRESHOLDS_PATH)
    if thresholds.shape[0] != len(LABEL_COLUMNS):
        raise ValueError(
            f"label_thresholds.npy has shape {thresholds.shape}, "
            f"expected ({len(LABEL_COLUMNS)},)"
        )

    thresholds = thresholds.copy()
    thresholds[4] = max(thresholds[4], 0.30)
    thresholds[13] = max(thresholds[13], 0.30)

    return model, vocab, thresholds


@st.cache_resource
def get_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a normalized tensor [1,3,224,224] on DEVICE."""
    pil_img = pil_img.convert("RGB")
    tfm = get_transform()
    t = tfm(pil_img)           
    t = t.unsqueeze(0)         
    return t.to(DEVICE)


def classify_with_thresholds(probs: np.ndarray,
                             thresholds: np.ndarray,
                             label_names):
    idx_sorted = np.argsort(-probs) 
    sorted_info = [
        (label_names[i], float(probs[i]))
        for i in idx_sorted
    ]

    positive_labels = [
        label_names[i]
        for i in range(len(label_names))
        if probs[i] >= thresholds[i]
    ]

    return sorted_info, positive_labels


def generate_explanation(model: MultiTaskModel,
                         img_tensor: torch.Tensor,
                         vocab: Vocab,
                         max_len: int = 40) -> str:

    bos_idx = vocab.stoi.get(BOS_TOKEN, None)
    eos_idx = vocab.stoi.get(EOS_TOKEN, None)
    if bos_idx is None or eos_idx is None:
        return "(BOS/EOS tokens not found in vocab; cannot generate explanation.)"

    with torch.no_grad():
        gen_ids = model.generate(
            img_tensor,
            bos_idx=bos_idx,
            eos_idx=eos_idx,
            max_len=max_len,
            device=DEVICE,
        ) 

    token_ids = gen_ids[0].cpu().tolist()
    text = vocab.decode(token_ids)

    text = " ".join(text.split())

    return text


def run_model_on_image(pil_img: Image.Image,
                       model: MultiTaskModel,
                       vocab: Vocab,
                       thresholds: np.ndarray):

    img_tensor = preprocess_image(pil_img)  

    with torch.no_grad():
        img_emb, _ = model.encoder(img_tensor)      
        logits = model.cls_head(img_emb)           
        probs = torch.sigmoid(logits).cpu().numpy()[0]  

    sorted_info, positive_labels = classify_with_thresholds(
        probs, thresholds, LABEL_COLUMNS
    )
    explanation = generate_explanation(model, img_tensor, vocab)

    return probs, sorted_info, positive_labels, explanation


def main():
    st.title("Explainable Chest X-ray Assistant")
    st.markdown(
    """
    ### How to interpret the output

    - The table shows the **probability** for each pathology (0–1).
    - Labels above their threshold are shown as **positive**.
    - The explanation text below is generated from the model’s decoder.
    """,
    unsafe_allow_html=True,
    )


    model, vocab, label_thresholds = load_model_vocab_thresholds()

    uploaded_file = st.file_uploader(
        "Upload a chest X-ray image (PNG/JPG/JPEG)",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        try:
            pil_img = Image.open(uploaded_file)
        except Exception as e:
            st.error(f"Could not open image: {e}")
            return

        st.subheader("Input X-ray")
        st.image(pil_img, caption="Uploaded image", use_column_width=True)

        if st.button("Run model"):
            with st.spinner("Analyzing X-ray..."):
                probs, sorted_info, positive_labels, explanation = run_model_on_image(
                    pil_img, model, vocab, label_thresholds
                )


            st.subheader("Predicted findings (sorted by probability)")
            for name, p in sorted_info:
                st.write(f"{name}: {p:.3f}")

            max_prob = float(probs.max())


            if len(positive_labels) == 0 or max_prob < 0.35:
                st.markdown(
                    "**Labels considered POSITIVE (after per-label thresholds):** "
                    "_None with strong confidence — this X-ray may be normal or outside "
                    "the 14-label set._"
                )
            else:
                st.markdown(
                    "**Labels considered POSITIVE (after per-label thresholds):** "
                    + ", ".join(positive_labels)
                )


            st.subheader("Generated explanation (why the model thinks this)")
            st.write(explanation or "(No explanation generated.)")


if __name__ == "__main__":
    main()
