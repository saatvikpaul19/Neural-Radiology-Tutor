import re
import pickle
from collections import Counter
from typing import List

from config import (
    PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
    EVIDENCE_TAG, FINDING_TAG, REASON_TAG, VOCAB_PATH
)


class Vocab:
    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.stoi = {}
        self.itos = []

    def _basic_tokenize(self, text: str) -> List[str]:
        text = text.strip()
        for tag in (EVIDENCE_TAG, FINDING_TAG, REASON_TAG):
            text = text.replace(tag, f" {tag} ")
        tokens = re.findall(r"\w+|[^\w\s]", text)
        return tokens

    def build(self, texts: List[str]):
        counter = Counter()
        for t in texts:
            counter.update(self._basic_tokenize(t))

        self.itos = [
            PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
            EVIDENCE_TAG, FINDING_TAG, REASON_TAG,
        ]
        for tok, freq in counter.items():
            if freq >= self.min_freq and tok not in self.itos:
                self.itos.append(tok)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    def encode(self, text: str, add_bos_eos: bool = True, max_len: int = 96):
        tokens = self._basic_tokenize(text)
        if add_bos_eos:
            tokens = [BOS_TOKEN] + tokens + [EOS_TOKEN]
        ids = [self.stoi.get(t, self.stoi[UNK_TOKEN]) for t in tokens]
        if len(ids) > max_len:
            ids = ids[:max_len]
            ids[-1] = self.stoi[EOS_TOKEN]
        return ids

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            if i < 0 or i >= len(self.itos):
                continue
            tok = self.itos[i]
            if tok == EOS_TOKEN:
                break
            if tok in (PAD_TOKEN, BOS_TOKEN):
                continue
            toks.append(tok)
        return " ".join(toks)

    def __len__(self):
        return len(self.itos)

    def save(self, path: str = VOCAB_PATH):
        with open(path, "wb") as f:
            pickle.dump({"itos": self.itos, "min_freq": self.min_freq}, f)

    @classmethod
    def load(cls, path: str = VOCAB_PATH):
        with open(path, "rb") as f:
            data = pickle.load(f)
        v = cls(min_freq=data["min_freq"])
        v.itos = data["itos"]
        v.stoi = {tok: idx for idx, tok in enumerate(v.itos)}
        return v
