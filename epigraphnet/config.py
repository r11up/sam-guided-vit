"""Central configuration dataclasses for EpigraphNet.

Default values reproduce the hyperparameters reported in the paper
(Sections II-B, II-C, III-B, III-C, IV-A).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class BrightnessGroupConfig:
    """Group-specific morphological parameters (Section II-B)."""

    name: str
    mean_intensity_range: Tuple[float, float]
    threshold: int
    kernel_size: int


@dataclass
class MorphologyConfig:
    groups: Tuple[BrightnessGroupConfig, ...] = field(
        default_factory=lambda: (
            BrightnessGroupConfig("light", (170.0, 256.0), threshold=180, kernel_size=3),
            BrightnessGroupConfig("moderate", (85.0, 170.0), threshold=127, kernel_size=5),
            BrightnessGroupConfig("dark", (0.0, 85.0), threshold=85, kernel_size=7),
        )
    )


@dataclass
class SAM2Config:
    model_cfg: str = "sam2_hiera_l.yaml"
    checkpoint: str = "checkpoints/sam2_hiera_large.pt"
    device: str = "cuda"
    mask_logit_threshold: float = 0.0
    min_component_area: int = 100  # A_min
    centroid_fallback_px: float = 20.0  # delta
    input_size: int = 1024


@dataclass
class ClassBalanceConfig:
    min_train_samples_per_class: int = 50
    synthetic_shear_deg: float = 10.0
    synthetic_scale_range: Tuple[float, float] = (0.9, 1.1)
    min_samples_to_keep_class: int = 10


@dataclass
class AugmentationConfig:
    horizontal_flip_p: float = 0.5
    rotation_deg: float = 15.0
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class ViTConfig:
    # The .augreg_in21k tag selects pure ImageNet-21k supervised weights;
    # the paper identifies 21k supervised pretraining (vs. DeiT's CNN-teacher
    # distillation) as the critical differentiator (Section IV-C).
    model_name: str = "vit_base_patch16_224.augreg_in21k"
    pretrained: bool = True
    image_size: int = 224
    num_classes: int = 132
    drop_path_rate: float = 0.1


@dataclass
class TrainConfig:
    epochs: int = 50
    warmup_epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    mixed_precision: bool = True
    num_workers: int = 8
    seed: int = 42
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15


@dataclass
class EpigraphNetConfig:
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    sam2: SAM2Config = field(default_factory=SAM2Config)
    class_balance: ClassBalanceConfig = field(default_factory=ClassBalanceConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    vit: ViTConfig = field(default_factory=ViTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data_root: str = "data/processed"
    manifest_csv: str = "data/processed/manifest.csv"
    output_dir: str = "outputs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EpigraphNetConfig":
        with open(path, "r") as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls()
        _apply_overrides(cfg, raw)
        return cfg


def _apply_overrides(cfg: EpigraphNetConfig, raw: dict) -> None:
    """Shallow override of nested dataclass fields from a flat/nested YAML dict."""
    for section, values in raw.items():
        if not hasattr(cfg, section) or values is None:
            continue
        sub = getattr(cfg, section)
        if isinstance(values, dict):
            for k, v in values.items():
                if not hasattr(sub, k):
                    continue
                if section == "morphology" and k == "groups":
                    # YAML gives a list of dicts; rebuild the dataclasses so
                    # morphology code can rely on attribute access.
                    v = tuple(
                        BrightnessGroupConfig(
                            name=g["name"],
                            mean_intensity_range=tuple(g["mean_intensity_range"]),
                            threshold=int(g["threshold"]),
                            kernel_size=int(g["kernel_size"]),
                        )
                        for g in v
                    )
                setattr(sub, k, v)
        else:
            setattr(cfg, section, values)
