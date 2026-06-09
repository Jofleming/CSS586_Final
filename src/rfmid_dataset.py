from __future__ import annotations
from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class RFMiDBinaryDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform=None, use_labels=True):
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)
        self.df = pd.read_csv(self.csv_path)
        self.transform = transform
        self.use_labels = use_labels

        required = {"ID", "Disease_Risk"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in {self.csv_path}: {missing}")

        self.df["ID"] = self.df["ID"].astype(str)
        self.df["Disease_Risk"] = self.df["Disease_Risk"].astype(int)

    def __len__(self):
        return len(self.df)

    def _image_path(self, image_id: str) -> Path:
        return self.image_dir / f"{image_id}.png"

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row["ID"]
        image_path = self._image_path(image_id)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        if self.use_labels:
            label = int(row["Disease_Risk"])
            return image, label

        return image

    def class_counts(self):
        vc = self.df["Disease_Risk"].value_counts().sort_index().to_dict()
        return {int(k): int(v) for k, v in vc.items()}

    def num_samples(self):
        return len(self.df)