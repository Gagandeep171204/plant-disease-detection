import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from plant_disease.config import CLASSES, DATA, MAN

from .transforms import build_transforms


class Leaves(Dataset):
    def __init__(self, split, smoke=False):
        df = pd.read_csv(MAN / f"{split}.csv")
        if smoke:
            df = df.groupby("label").head(2)
        self.rows = [
            (DATA / r.path, list(CLASSES).index(r.label)) for r in df.itertuples()
        ]
        self.transform = build_transforms(split == "train")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        with Image.open(path) as img:
            return self.transform(ImageOps.exif_transpose(img).convert("RGB")), label


def loader(split, batch, smoke=False, workers=0):
    return DataLoader(
        Leaves(split, smoke),
        batch_size=batch,
        shuffle=split == "train",
        num_workers=workers,
        persistent_workers=workers > 0,
    )
