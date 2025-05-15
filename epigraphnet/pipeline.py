"""End-to-end EpigraphNet inference pipeline (Section III-A, Fig. 2):

  (1) brightness-adaptive morphological preprocessing
  (2) SAM2-Large zero-shot segmentation from a bounding-box prompt
  (3) morphological mask filtering (hole-filling, small-object removal, closing)
  (4) background-suppressed symbol extraction
  (5) ViT-B/16 classification via patch-level self-attention ("Slice Voting")

Reported latency: ~18 ms/sign on an A100 (12 ms ViT + ~6 ms amortised SAM2).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from .config import EpigraphNetConfig
from .data.augmentation import build_eval_transforms
from .models.vit_classifier import EpigraphNetViT
from .preprocessing.morphology import enhance_rgb_for_sam2
from .segmentation.sam2_segmenter import SAM2Segmenter, extract_symbol

BBox = Tuple[float, float, float, float]


@dataclass
class PredictionResult:
    label_id: int
    label_name: Optional[str]
    probs: torch.Tensor
    used_sam2_fallback: bool
    latency_ms: float


class EpigraphNetPipeline:
    def __init__(
        self,
        config: Optional[EpigraphNetConfig] = None,
        classifier: Optional[EpigraphNetViT] = None,
        segmenter: Optional[SAM2Segmenter] = None,
        id_to_label: Optional[List[str]] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.config = config or EpigraphNetConfig()
        self.device = torch.device(device)
        self.segmenter = segmenter or SAM2Segmenter(self.config.sam2)
        self.classifier = (classifier or EpigraphNetViT(self.config.vit)).to(self.device).eval()
        self.id_to_label = id_to_label
        self.transform = build_eval_transforms(self.config.vit.image_size, self.config.augmentation)

    @torch.no_grad()
    def predict(self, tablet_image_rgb: np.ndarray, bbox: BBox) -> PredictionResult:
        start = time.perf_counter()

        enhanced = enhance_rgb_for_sam2(tablet_image_rgb, self.config.morphology)
        seg_result = self.segmenter.segment(enhanced, bbox)
        # Paper: classifier consumes binary symbol masks; centroid-fallback
        # cases fall back to the raw bounding-box crop (Sections II-C, III-B).
        mode = "raw" if seg_result.used_fallback else "binary"
        symbol_crop = extract_symbol(tablet_image_rgb, seg_result.mask, bbox, mode=mode)

        pil_crop = Image.fromarray(symbol_crop).convert("RGB")
        tensor = self.transform(pil_crop).unsqueeze(0).to(self.device)

        logits = self.classifier(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
        label_id = int(torch.argmax(probs).item())
        label_name = self.id_to_label[label_id] if self.id_to_label else None

        latency_ms = (time.perf_counter() - start) * 1000.0
        return PredictionResult(
            label_id=label_id,
            label_name=label_name,
            probs=probs,
            used_sam2_fallback=seg_result.used_fallback,
            latency_ms=latency_ms,
        )

    def predict_topk(self, tablet_image_rgb: np.ndarray, bbox: BBox, k: int = 5):
        result = self.predict(tablet_image_rgb, bbox)
        k = min(k, result.probs.numel())
        topk_probs, topk_ids = torch.topk(result.probs, k)
        names = [self.id_to_label[i] if self.id_to_label else str(i) for i in topk_ids.tolist()]
        return list(zip(names, topk_probs.tolist())), result
