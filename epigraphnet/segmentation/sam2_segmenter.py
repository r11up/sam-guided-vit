"""Zero-shot SAM2-Large segmentation from bounding-box prompts (Section III-B).

For each annotated sign, the OCHRE bounding box (x1, y1, x2, y2) is passed to
the frozen, pretrained SAM2-Large model as a box prompt; the highest-IoU
candidate mask is retained and no SAM2 fine-tuning is performed. Masks are
binarised at logit-confidence threshold tau=0.0; holes are filled; connected
components smaller than A_min=100 pixels are removed; morphological closing
suppresses boundary artefacts. Masks whose centroid deviates more than
delta=20 pixels from the bounding-box centre are rejected and replaced with
the raw bounding-box crop (fallback), predominantly triggered on heavily
eroded tablets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from ..config import SAM2Config

BBox = Tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class SegmentationResult:
    mask: np.ndarray  # HxW bool
    used_fallback: bool
    iou_score: float
    centroid: Tuple[float, float]
    bbox: BBox


class SAM2Segmenter:
    """Thin wrapper around facebookresearch/sam2's SAM2ImagePredictor.

    The `sam2` package is a heavyweight, checkpoint-dependent dependency, so
    it is imported lazily -- everything else in EpigraphNet (preprocessing,
    dataset, training on pre-extracted crops) works without it installed.

    Install: pip install "sam2 @ git+https://github.com/facebookresearch/sam2.git"
    Checkpoint: download sam2_hiera_large.pt per the sam2 repo instructions
    and point `config.checkpoint` / `config.model_cfg` at it.
    """

    def __init__(self, config: Optional[SAM2Config] = None):
        self.config = config or SAM2Config()
        self._predictor = None

    def _load(self):
        if self._predictor is not None:
            return self._predictor
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "The 'sam2' package is required for zero-shot segmentation. "
                "Install it with: pip install \"sam2 @ git+https://github.com/facebookresearch/sam2.git\" "
                "and download the SAM2-Large checkpoint (see README)."
            ) from e

        device = self.config.device if torch.cuda.is_available() else "cpu"
        sam2_model = build_sam2(self.config.model_cfg, self.config.checkpoint, device=device)
        self._predictor = SAM2ImagePredictor(sam2_model)
        return self._predictor

    def segment(self, image_rgb: np.ndarray, bbox: BBox) -> SegmentationResult:
        """Segment a single sign given its OCHRE bounding box prompt."""
        predictor = self._load()
        predictor.set_image(image_rgb)

        box = np.array(bbox, dtype=np.float32)
        # With return_logits=True the FIRST return value holds full-resolution
        # mask logits; the third value is the low-res (256x256) mask input for
        # iterative prompting and must NOT be thresholded at image scale.
        mask_logits, scores, _low_res_logits = predictor.predict(
            box=box[None, :],
            multimask_output=True,
            return_logits=True,
        )

        best_idx = int(np.argmax(scores))
        best_logits = mask_logits[best_idx]
        best_score = float(scores[best_idx])

        binary_mask = (best_logits > self.config.mask_logit_threshold).astype(np.uint8)
        refined_mask = self._refine_mask(binary_mask)

        centroid = self._compute_centroid(refined_mask)
        bbox_center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)

        used_fallback = False
        if centroid is None or self._distance(centroid, bbox_center) > self.config.centroid_fallback_px:
            refined_mask = self._bbox_fallback_mask(image_rgb.shape[:2], bbox)
            centroid = bbox_center
            used_fallback = True

        return SegmentationResult(
            mask=refined_mask.astype(bool),
            used_fallback=used_fallback,
            iou_score=best_score,
            centroid=centroid,
            bbox=bbox,
        )

    def _refine_mask(self, binary_mask: np.ndarray) -> np.ndarray:
        """Hole-filling, small-object removal (A_min), morphological closing."""
        filled = binary_fill_holes(binary_mask.astype(bool)).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
        cleaned = np.zeros_like(filled)
        for label in range(1, num_labels):  # skip background label 0
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= self.config.min_component_area:
                cleaned[labels == label] = 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        return closed

    @staticmethod
    def _compute_centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        return (float(xs.mean()), float(ys.mean()))

    @staticmethod
    def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _bbox_fallback_mask(image_shape: Tuple[int, int], bbox: BBox) -> np.ndarray:
        h, w = image_shape
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        return mask


def extract_symbol(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    bbox: BBox,
    pad: int = 2,
    mode: str = "binary",
) -> np.ndarray:
    """Background-suppressed symbol extraction (Section III-A, step 4).

    Modes:
      - "binary" (default): white-on-black binary symbol crop. This is the
        paper's classifier input -- the ViT is fine-tuned on the
        "binary-mask domain" (Section II-C) and Figs. 1-2 show extracted
        symbols as binary wedge patterns.
      - "raw": plain bounding-box crop of the original image. Used when the
        centroid fallback rejects the SAM2 mask ("replaced with the raw
        bounding-box crop", Section III-B).
      - "masked_rgb": original pixels inside the mask, zero elsewhere
        (kept for experimentation; not the paper's configuration).
    """
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

    if mode == "raw":
        return image_rgb[y1:y2, x1:x2]
    if mode == "binary":
        binary = np.where(mask.astype(bool), 255, 0).astype(np.uint8)
        binary_rgb = np.stack([binary] * 3, axis=-1)
        return binary_rgb[y1:y2, x1:x2]
    if mode == "masked_rgb":
        suppressed = image_rgb.copy()
        suppressed[~mask.astype(bool)] = 0
        return suppressed[y1:y2, x1:x2]
    raise ValueError(f"Unknown extraction mode '{mode}' (binary|raw|masked_rgb)")
