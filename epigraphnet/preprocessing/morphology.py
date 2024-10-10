"""Brightness-adaptive morphological preprocessing (paper Section II-B).

For each tablet image, binary thresholding followed by morphological opening
(erosion then dilation) suppresses surface noise, and closing (dilation then
erosion) fills gaps in sign impressions. A uniform threshold is inapplicable
across all tablets owing to significant brightness variation: each image is
assigned to one of three brightness groups (light, moderate, dark) based on
mean pixel intensity and processed with group-specific parameters:

    light    T_g=180, 3x3 structuring element
    moderate T_g=127, 5x5 structuring element
    dark     T_g=85,  7x7 structuring element

The enhanced (opened+closed) mask is merged with the original grayscale
image to produce a high-contrast input for downstream SAM2 segmentation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from ..config import MorphologyConfig

BrightnessGroup = Literal["light", "moderate", "dark"]


@dataclass
class MorphologyResult:
    group: BrightnessGroup
    mean_intensity: float
    threshold: int
    kernel_size: int
    binary_mask: np.ndarray
    enhanced_gray: np.ndarray


def _select_group(mean_intensity: float, config: MorphologyConfig):
    """Pick the brightness group whose intensity range contains the mean;
    clamp to the nearest boundary group if outside every range."""
    for group in config.groups:
        lo, hi = group.mean_intensity_range
        if lo <= mean_intensity < hi:
            return group
    groups_sorted = sorted(config.groups, key=lambda g: g.mean_intensity_range[0])
    if mean_intensity < groups_sorted[0].mean_intensity_range[0]:
        return groups_sorted[0]
    return groups_sorted[-1]


def classify_brightness(
    image: np.ndarray, config: MorphologyConfig | None = None
) -> BrightnessGroup:
    """Assign an image to a brightness group by mean pixel intensity."""
    config = config or MorphologyConfig()
    gray = _to_gray(image)
    return _select_group(float(gray.mean()), config).name  # type: ignore[return-value]


def morphological_enhance(
    image: np.ndarray, config: MorphologyConfig | None = None
) -> MorphologyResult:
    """Apply group-specific binary thresholding + opening + closing.

    Args:
        image: HxWx3 (BGR/RGB) or HxW grayscale uint8 array.
        config: optional MorphologyConfig overriding default group parameters.

    Returns:
        MorphologyResult with the binary mask and an enhanced grayscale image
        (original gray pixels retained where the mask is foreground, zero
        elsewhere) ready to be fed to SAM2 as a high-contrast prompt image.
    """
    config = config or MorphologyConfig()
    gray = _to_gray(image)
    mean_intensity = float(gray.mean())
    group_cfg = _select_group(mean_intensity, config)

    threshold = group_cfg.threshold
    ksize = group_cfg.kernel_size

    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)  # erosion then dilation
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)  # dilation then erosion

    enhanced_gray = np.where(closed > 0, gray, 0).astype(np.uint8)

    return MorphologyResult(
        group=group_cfg.name,  # type: ignore[arg-type]
        mean_intensity=mean_intensity,
        threshold=threshold,
        kernel_size=ksize,
        binary_mask=closed,
        enhanced_gray=enhanced_gray,
    )


def enhance_rgb_for_sam2(image_rgb: np.ndarray, config: MorphologyConfig | None = None) -> np.ndarray:
    """Produce a 3-channel image suitable as a SAM2 prompt input.

    SAM2 expects a 3-channel image; we replicate the enhanced grayscale
    channel to preserve spatial structure while suppressing background noise
    that would otherwise mislead the box-prompted mask decoder.
    """
    result = morphological_enhance(image_rgb, config)
    return cv2.cvtColor(result.enhanced_gray, cv2.COLOR_GRAY2RGB)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.shape[2] == 4:
        image = image[:, :, :3]
    return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
