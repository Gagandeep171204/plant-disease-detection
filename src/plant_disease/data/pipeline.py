import hashlib

import imagehash
import pandas as pd
from PIL import Image, ImageOps

from plant_disease.config import CLASSES, DATA, MAN, REPORT, REV, digest, read, save


def audit_dataset():
    MAN.mkdir(parents=True, exist_ok=True)
    groups = read(DATA / "leaf-map.json")
    rows = []
    excluded = []
    for split in ["test", "train"]:
        for name in (DATA / f"color_{split}.txt").read_text().splitlines():
            path = DATA / name
            label = path.parent.name
            if label not in CLASSES or not path.resolve().is_relative_to(
                DATA.resolve() / "raw/color"
            ):
                raise ValueError(name)
            try:
                with Image.open(path) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    pixels = hashlib.sha256(rgb.tobytes()).hexdigest()
                    perceptual = str(imagehash.dhash(rgb))
            except OSError as exc:
                excluded.append([name, str(exc)])
                continue
            key = path.stem.split("___")[-1].lower().strip()
            matches = [v for v in groups.get(key, []) if v.startswith(label + ":::")]
            rows.append(
                dict(
                    path=name,
                    label=label,
                    source=split,
                    sha=digest(path),
                    pixels=pixels,
                    dhash=perceptual,
                    leaf="|".join(matches),
                    width=rgb.width,
                    height=rgb.height,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(MAN / "audit.csv", index=False)
    pd.DataFrame(excluded, columns=["path", "reason"]).to_csv(
        MAN / "invalid.csv", index=False
    )
    summary = dict(
        revision=REV,
        decoded=len(frame),
        invalid=len(excluded),
        classes=frame.label.nunique(),
        without_leaf_id=int((frame.leaf == "").sum()),
        duplicates=int(frame.pixels.duplicated().sum()),
    )
    save(MAN / "audit.json", summary)
    print(summary)


def build_manifest():
    df = pd.read_csv(MAN / "audit.csv", keep_default_na=False)
    conflicts = df.groupby("pixels").label.transform("nunique") > 1
    reject = conflicts | df.pixels.duplicated()
    df[reject].assign(
        reason=conflicts[reject].map(
            {True: "conflicting labels", False: "duplicate pixels"}
        )
    ).to_csv(MAN / "excluded.csv", index=False)
    df = df[~reject].copy()
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in df.itertuples():
        for leaf in filter(None, row.leaf.split("|")):
            parent[root(leaf)] = root(row.dhash)
    df["group"] = df.dhash.map(root)
    overlap = (df.source == "train") & df.group.isin(df[df.source == "test"].group)
    df[overlap].to_csv(MAN / "overlap.csv", index=False)
    df[~overlap].to_csv(MAN / "dataset.csv", index=False)
    print("Quarantined training overlaps", overlap.sum())


def validate(df):
    if set(df.split) != {"train", "validation", "test"}:
        raise ValueError("Missing partition")
    for part, frame in df.groupby("split"):
        if set(frame.label) != set(CLASSES):
            raise ValueError(f"Incomplete classes in {part}")
    for key in ["sha", "pixels", "group"]:
        if df.groupby(key).split.nunique().max() > 1:
            raise ValueError(f"Leakage: {key}")
    if ((df.source == "test") != (df.split == "test")).any():
        raise ValueError("Test partition changed")


def create_splits():
    import numpy as np

    df = pd.read_csv(MAN / "dataset.csv", keep_default_na=False)
    df["split"] = df.source
    rng = np.random.default_rng(42)
    chosen = set()
    for label, part in df[df.source == "train"].groupby("label"):
        counts = part.group.value_counts()
        total = 0
        for group in rng.permutation(counts.index):
            if total >= len(part) * 0.15:
                break
            chosen.add(group)
            total += counts[group]
    df.loc[df.group.isin(chosen), "split"] = "validation"
    validate(df)
    df.to_csv(MAN / "all.csv", index=False)
    for name, part in df.groupby("split"):
        part.to_csv(MAN / f"{name}.csv", index=False)
    print(df.split.value_counts())


def eda():
    import matplotlib.pyplot as plt
    from torchvision.transforms import ToTensor
    from torchvision.utils import save_image

    from plant_disease.data.transforms import build_transforms

    dest = REPORT / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(MAN / "all.csv")
    pd.crosstab(frame.label, frame.split).plot.barh(stacked=True, figsize=(12, 12))
    plt.tight_layout()
    plt.savefig(dest / "distribution.png")
    plt.close()
    samples = []
    for name in frame[frame.split == "train"].groupby("label").first().path:
        with Image.open(DATA / name) as im:
            rgb = im.convert("RGB")
            samples.extend(
                [
                    ToTensor()(rgb.resize((224, 224))),
                    build_transforms(True, normalize=False)(rgb),
                ]
            )
    save_image(samples, dest / "augmentation.png", nrow=8)
