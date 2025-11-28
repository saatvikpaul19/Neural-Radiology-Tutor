import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import DATA_ROOT, LABEL_COLUMNS, NUM_LABELS


class NIHChestXray(Dataset):


    def __init__(self, df: pd.DataFrame, img_root: str, train: bool = True):
        self.df = df.reset_index(drop=True)
        self.img_root = img_root

        if train:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel_path = row["image_path"]
        img_path = os.path.join(self.img_root, rel_path)

        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)

        label_vec = torch.zeros(NUM_LABELS, dtype=torch.float32)
        for i, col in enumerate(LABEL_COLUMNS):
            val = row.get(col, 0)
            try:
                v = float(val)
            except Exception:
                v = 0.0
            label_vec[i] = 1.0 if v >= 0.5 else 0.0

        return img, label_vec


def make_nih_loaders(batch_size: int,
                     val_size: float = 0.1,
                     test_size: float = 0.1,
                     seed: int = 42):

    from sklearn.model_selection import train_test_split

    csv_path = os.path.join(DATA_ROOT, "nih_labels.csv")
    df = pd.read_csv(csv_path)

    train_df, temp_df = train_test_split(
        df,
        test_size=val_size + test_size,
        random_state=seed,
        shuffle=True,
    )
    relative_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=seed,
        shuffle=True,
    )

    img_root = DATA_ROOT  

    train_ds = NIHChestXray(train_df, img_root, train=True)
    val_ds = NIHChestXray(val_df, img_root, train=False)
    test_ds = NIHChestXray(test_df, img_root, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, train_df, val_df, test_df
