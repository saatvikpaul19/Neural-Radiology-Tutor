
import os
from typing import List, Tuple

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import pydicom
import numpy as np

from config import (
    IU_CSV, IU_IMG_DIR,
    LABEL_COLUMNS, NUM_LABELS,
    MAX_SEQ_LEN,
    EVIDENCE_TAG, FINDING_TAG, REASON_TAG,
)
from vocab import Vocab


def build_reasoning_text(findings: str, impression: str) -> str:

    f = findings.strip() if isinstance(findings, str) else ""
    i = impression.strip() if isinstance(impression, str) else ""

    evidence = f if f else "no obvious abnormality"
    finding = f if f else "no significant finding"
    reason = i if i else "no strong clinical impression described"

    return f"{EVIDENCE_TAG} {evidence} {FINDING_TAG} {finding} {REASON_TAG} {reason}"


class IUChestXrayMultiTask(Dataset):

    def __init__(self, df: pd.DataFrame, img_root: str,
                 vocab: Vocab, max_len: int = MAX_SEQ_LEN,
                 train: bool = True):
        self.df = df.reset_index(drop=True)
        self.img_root = img_root
        self.vocab = vocab
        self.max_len = max_len
        self.train = train

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_root, row["image_path"])

        if img_path.lower().endswith(".dcm"):
            ds = pydicom.dcmread(img_path)
            arr = ds.pixel_array.astype("float32")

            arr = arr - arr.min()
            denom = arr.max() + 1e-8
            arr = (arr / denom) * 255.0
            arr = arr.astype("uint8")

            img = Image.fromarray(arr).convert("RGB")
        else:
            img = Image.open(img_path).convert("RGB")

        img = self.transform(img)

        findings = row.get("findings", "")
        impression = row.get("impression", "")
        reasoning_text = build_reasoning_text(findings, impression)

        token_ids = self.vocab.encode(reasoning_text, add_bos_eos=True, max_len=self.max_len)
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)

        label_vec = torch.zeros(NUM_LABELS, dtype=torch.float32)
        for i, col in enumerate(LABEL_COLUMNS):
            val = row.get(col, 0)
            try:
                v = float(val)
            except Exception:
                v = 0.0
            label_vec[i] = 1.0 if v >= 0.5 else 0.0

        return img, input_ids, target_ids, label_vec, reasoning_text


def iu_collate_fn(batch: List[Tuple]):
    imgs, inps, tgts, labels, raw_texts = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    labels = torch.stack(labels, dim=0)

    max_len = max(seq.size(0) for seq in inps)
    pad_idx = 0 

    padded_inps = []
    padded_tgts = []
    for inp, tgt in zip(inps, tgts):
        pad_len = max_len - inp.size(0)
        padded_inps.append(torch.cat([inp, torch.full((pad_len,), pad_idx, dtype=torch.long)]))
        padded_tgts.append(torch.cat([tgt, torch.full((pad_len,), pad_idx, dtype=torch.long)]))

    return (imgs,
            torch.stack(padded_inps, dim=0),
            torch.stack(padded_tgts, dim=0),
            labels,
            list(raw_texts))


def build_vocab_from_df(df: pd.DataFrame, min_freq: int = 2) -> Vocab:
    texts = []
    for _, row in df.iterrows():
        findings = row.get("findings", "")
        impression = row.get("impression", "")
        texts.append(build_reasoning_text(findings, impression))
    vocab = Vocab(min_freq=min_freq)
    vocab.build(texts)
    return vocab


def make_iu_loaders(vocab: Vocab, batch_size: int,
                    val_size: float = 0.1,
                    test_size: float = 0.1,
                    seed: int = 42):
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(IU_CSV)

    assert vocab.stoi["<PAD>"] == 0

    train_df, temp_df = train_test_split(df, test_size=val_size + test_size,
                                         random_state=seed, shuffle=True)
    relative_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(temp_df, test_size=relative_test,
                                       random_state=seed, shuffle=True)

    train_ds = IUChestXrayMultiTask(train_df, IU_IMG_DIR, vocab, train=True)
    val_ds = IUChestXrayMultiTask(val_df, IU_IMG_DIR, vocab, train=False)
    test_ds = IUChestXrayMultiTask(test_df, IU_IMG_DIR, vocab, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=iu_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=iu_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=iu_collate_fn)
    return train_loader, val_loader, test_loader
