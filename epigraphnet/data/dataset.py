"""PFA dataset loading, stratified splitting, and class-imbalance handling
(Section II-A, II-C).

Expected manifest CSV schema (see scripts/prepare_dataset.py):

    crop_path,label,tablet_id
    data/processed/crops/00001.png,SILA,P-1234
    ...

`crop_path` points to an already segmentation-extracted symbol image
(output of the SAM2 pipeline / epigraphnet.segmentation.extract_symbol).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from ..config import ClassBalanceConfig, TrainConfig
from .augmentation import build_synthetic_affine_transform


@dataclass
class Sample:
    crop_path: str
    label: int
    is_synthetic: bool = False


class PFADataset(Dataset):
    """Symbol-crop classification dataset with optional synthetic oversampling."""

    def __init__(
        self,
        samples: List[Sample],
        transform=None,
        synthetic_transform=None,
    ):
        self.samples = samples
        self.transform = transform
        self.synthetic_transform = synthetic_transform or build_synthetic_affine_transform()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample.crop_path).convert("RGB")
        if sample.is_synthetic:
            image = self.synthetic_transform(image)
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label

    @property
    def targets(self) -> List[int]:
        return [s.label for s in self.samples]


def load_manifest(manifest_csv: str | Path, min_samples_to_keep_class: int = 10) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load manifest, drop classes with < min_samples_to_keep_class examples.

    Returns the filtered dataframe (with an integer `label_id` column) and
    the label-name -> label-id mapping.
    """
    # keep_default_na=False: sign transliterations such as "NA" are literal
    # labels (see Fig. 3), not missing-value sentinels.
    df = pd.read_csv(manifest_csv, keep_default_na=False, na_values=[])
    counts = df["label"].value_counts()
    keep_labels = counts[counts >= min_samples_to_keep_class].index
    df = df[df["label"].isin(keep_labels)].reset_index(drop=True)

    label_names = sorted(df["label"].unique())
    label_to_id = {name: i for i, name in enumerate(label_names)}
    df["label_id"] = df["label"].map(label_to_id)
    return df, label_to_id


def build_stratified_splits(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 stratified train/val/test split (Section II-C)."""
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    train_df, temp_df = train_test_split(
        df,
        train_size=train_frac,
        stratify=df["label_id"],
        random_state=seed,
    )
    relative_val = val_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val,
        stratify=temp_df["label_id"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def oversample_rare_classes(
    train_df: pd.DataFrame,
    class_cfg: Optional[ClassBalanceConfig] = None,
    seed: int = 42,
) -> List[Sample]:
    """Duplicate samples of classes with < min_train_samples_per_class,
    flagging the extra copies as synthetic so the dataset applies the
    random-affine (shear/scale) transform to them at load time.
    """
    class_cfg = class_cfg or ClassBalanceConfig()
    rng = np.random.default_rng(seed)
    min_n = class_cfg.min_train_samples_per_class

    samples: List[Sample] = [
        Sample(row.crop_path, int(row.label_id), is_synthetic=False)
        for row in train_df.itertuples()
    ]

    for label_id, group in train_df.groupby("label_id"):
        n = len(group)
        if n >= min_n:
            continue
        deficit = min_n - n
        paths = group["crop_path"].to_numpy()
        extra_paths = rng.choice(paths, size=deficit, replace=True)
        samples.extend(Sample(p, int(label_id), is_synthetic=True) for p in extra_paths)

    return samples


def compute_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights for the cross-entropy loss (Section II-C).

    weight_c = N / (num_classes * count_c), matching standard inverse-
    frequency weighting so that the mean weight is ~1.
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    for label in labels:
        counts[label] += 1
    counts = np.maximum(counts, 1.0)  # avoid div-by-zero for absent classes
    n = counts.sum()
    weights = n / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_datasets(
    manifest_csv: str | Path,
    train_cfg: Optional[TrainConfig] = None,
    class_cfg: Optional[ClassBalanceConfig] = None,
    image_size: int = 224,
):
    """End-to-end helper: load manifest -> split -> oversample -> Dataset objects."""
    from .augmentation import build_eval_transforms, build_train_transforms

    train_cfg = train_cfg or TrainConfig()
    class_cfg = class_cfg or ClassBalanceConfig()

    df, label_to_id = load_manifest(manifest_csv, class_cfg.min_samples_to_keep_class)
    train_df, val_df, test_df = build_stratified_splits(
        df, train_cfg.train_frac, train_cfg.val_frac, train_cfg.test_frac, train_cfg.seed
    )

    train_samples = oversample_rare_classes(train_df, class_cfg, train_cfg.seed)
    val_samples = [Sample(r.crop_path, int(r.label_id)) for r in val_df.itertuples()]
    test_samples = [Sample(r.crop_path, int(r.label_id)) for r in test_df.itertuples()]

    train_ds = PFADataset(train_samples, transform=build_train_transforms(image_size))
    val_ds = PFADataset(val_samples, transform=build_eval_transforms(image_size))
    test_ds = PFADataset(test_samples, transform=build_eval_transforms(image_size))

    class_weights = compute_class_weights([s.label for s in train_samples], len(label_to_id))

    return {
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "label_to_id": label_to_id,
        "class_weights": class_weights,
    }
