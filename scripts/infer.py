#!/usr/bin/env python
"""Run the full EpigraphNet pipeline on a single tablet image + bounding box.

Usage:
    python scripts/infer.py --image tablet.jpg --bbox 102 340 168 402 \\
        --checkpoint outputs/run/best.pt --sam2-checkpoint checkpoints/sam2_hiera_large.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without `pip install -e .`

from epigraphnet.config import EpigraphNetConfig
from epigraphnet.models.vit_classifier import build_vit_classifier
from epigraphnet.pipeline import EpigraphNetPipeline
from epigraphnet.segmentation.sam2_segmenter import SAM2Segmenter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sam2-checkpoint", default="checkpoints/sam2_hiera_large.pt")
    p.add_argument("--sam2-model-cfg", default="sam2_hiera_l.yaml")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    label_to_id = ckpt["label_to_id"]
    id_to_label = [None] * len(label_to_id)
    for name, idx in label_to_id.items():
        id_to_label[idx] = name

    cfg = EpigraphNetConfig()
    cfg.vit.num_classes = len(label_to_id)
    # Weights come from the checkpoint; skip the ImageNet pretrained download.
    cfg.vit.pretrained = False
    cfg.sam2.checkpoint = args.sam2_checkpoint
    cfg.sam2.model_cfg = args.sam2_model_cfg

    model = build_vit_classifier(cfg.vit)
    model.load_state_dict(ckpt["model_state"])

    pipeline = EpigraphNetPipeline(
        config=cfg,
        classifier=model,
        segmenter=SAM2Segmenter(cfg.sam2),
        id_to_label=id_to_label,
        device=args.device,
    )

    image = np.array(Image.open(args.image).convert("RGB"))
    topk, result = pipeline.predict_topk(image, tuple(args.bbox), k=args.topk)

    print(f"Predicted: {result.label_name} (fallback={result.used_sam2_fallback}, {result.latency_ms:.1f} ms)")
    print("Top-k:")
    for name, prob in topk:
        print(f"  {name:>10s}  {prob:.4f}")


if __name__ == "__main__":
    main()
