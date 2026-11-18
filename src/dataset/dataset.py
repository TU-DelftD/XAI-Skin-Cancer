from pathlib import Path

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset


CLASSES = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC"
]


class SkinCancerDataset(Dataset):

    def __init__(self, csv_path, images_dir, transform=None):

        self.df = pd.read_csv(csv_path)

        self.images_dir = Path(images_dir)
        self.transform = transform

        required_columns = {"image", "label"}

        if not required_columns.issubset(self.df.columns):
            raise ValueError(
                f"Missing columns: {required_columns - set(self.df.columns)}"
            )

        if self.df["label"].isna().any():
            raise ValueError("Missing class labels detected")

        self.labels = torch.tensor(
            self.df["label"].to_numpy(),
            dtype=torch.long
        )

        if not ((self.labels >= 0) & (self.labels < len(CLASSES))).all():
            raise ValueError("Invalid class labels detected")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_id = row["image"]
        label = self.labels[idx]

        image_path = self.images_dir / f"{image_id}.jpg"

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label