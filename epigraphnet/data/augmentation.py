"""Augmentation pipelines (Section II-C).

Training augmentation: random horizontal flip, random rotation (+/-15deg),
colour jitter (brightness/contrast +/-20%). Classes with fewer than 50
training samples receive additional synthetic copies via random affine
transforms (shear +/-10deg, scale 0.9-1.1) -- see `SyntheticAffine` and
`data.dataset.PFADataset` for how those extra copies are generated.

All images are resized to 224x224 (ViT) or 1024x1024 (SAM2) and normalised
with ImageNet statistics.
"""
from __future__ import annotations

from torchvision import transforms

from ..config import AugmentationConfig, ClassBalanceConfig


def build_train_transforms(
    image_size: int = 224,
    aug_cfg: AugmentationConfig | None = None,
) -> transforms.Compose:
    aug_cfg = aug_cfg or AugmentationConfig()
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=aug_cfg.horizontal_flip_p),
            transforms.RandomRotation(degrees=aug_cfg.rotation_deg),
            transforms.ColorJitter(
                brightness=aug_cfg.color_jitter_brightness,
                contrast=aug_cfg.color_jitter_contrast,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=aug_cfg.imagenet_mean, std=aug_cfg.imagenet_std),
        ]
    )


def build_eval_transforms(
    image_size: int = 224,
    aug_cfg: AugmentationConfig | None = None,
) -> transforms.Compose:
    aug_cfg = aug_cfg or AugmentationConfig()
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=aug_cfg.imagenet_mean, std=aug_cfg.imagenet_std),
        ]
    )


def build_synthetic_affine_transform(
    class_cfg: ClassBalanceConfig | None = None,
) -> transforms.RandomAffine:
    """Synthetic oversampling transform for rare classes (<50 train samples)."""
    class_cfg = class_cfg or ClassBalanceConfig()
    return transforms.RandomAffine(
        degrees=0,
        shear=class_cfg.synthetic_shear_deg,
        scale=class_cfg.synthetic_scale_range,
    )
