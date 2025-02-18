#!/usr/bin/env python
"""Evaluate a trained checkpoint: macro top-1/3/5 accuracy, per-class
precision/recall, Spearman rho vs. sign frequency (Table II), and the
top-N confused sign pairs (Fig. 3).

Usage:
    python scripts/evaluate.py --checkpoint outputs/run/best.pt \\
        --manifest data/processed/manifest.csv --output-dir outputs/run/eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without `pip install -e .`

from epigraphnet.config import EpigraphNetConfig
from epigraphnet.data.dataset import build_datasets
from epigraphnet.losses import build_inverse_frequency_criterion
from epigraphnet.engine import evaluate as run_eval
from epigraphnet.metrics import (
    confused_families_matrix,
    per_class_precision_recall,
    spearman_frequency_correlation,
    top_confused_pairs,
    topk_accuracy_macro,
)
from epigraphnet.models.baselines import BASELINE_REGISTRY, build_baseline
from epigraphnet.models.vit_classifier import build_vit_classifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--backbone", default="vit", choices=["vit", *sorted(BASELINE_REGISTRY)])
    p.add_argument("--output-dir", default="outputs/eval")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device)
    label_to_id = ckpt["label_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}
    num_classes = len(label_to_id)

    cfg = EpigraphNetConfig()
    cfg.vit.num_classes = num_classes
    data = build_datasets(args.manifest, cfg.train, cfg.class_balance, image_size=cfg.vit.image_size)
    if data["label_to_id"] != label_to_id:
        raise ValueError(
            "Label mapping derived from --manifest does not match the mapping "
            "stored in the checkpoint. Evaluate with the same manifest the "
            "model was trained on (class set and ordering must be identical)."
        )
    test_loader = DataLoader(data["test"], batch_size=cfg.train.batch_size, shuffle=False)

    # Weights come from the checkpoint; skip the ImageNet pretrained download.
    cfg.vit.pretrained = False
    if args.backbone == "vit":
        model = build_vit_classifier(cfg.vit)
    else:
        model = build_baseline(args.backbone, num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()

    criterion = build_inverse_frequency_criterion(None)
    stats = run_eval(model, test_loader, criterion, device)
    logits, targets = stats["logits"], stats["targets"]
    preds = logits.argmax(dim=1).numpy()
    targets_np = targets.numpy()

    topk = topk_accuracy_macro(logits, targets, ks=(1, 3, 5))
    precision, recall, support = per_class_precision_recall(preds, targets_np, num_classes)
    rho = spearman_frequency_correlation(support, precision, recall)

    class_names = [id_to_label[i] for i in range(num_classes)]
    confused = top_confused_pairs(preds, targets_np, class_names, top_n=10)

    results = {
        "top1_macro": topk[1],
        "top3_macro": topk[3],
        "top5_macro": topk[5],
        "mean_recall": float(np.mean(recall)),
        "mean_precision": float(np.mean(precision)),
        "spearman_precision_rho": rho["precision_rho"],
        "spearman_recall_rho": rho["recall_rho"],
        "top_confused_pairs": confused,
    }
    print(json.dumps(results, indent=2))
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # Per-class precision/recall bar-style summary, sorted by frequency.
    order = np.argsort(-support)
    plt.figure(figsize=(10, 4))
    plt.scatter(support[order], recall[order], s=10, alpha=0.6)
    plt.xlabel("Training sample count (class frequency)")
    plt.ylabel("Recall")
    plt.title(f"Recall vs. frequency (Spearman rho={rho['recall_rho']:.3f})")
    plt.tight_layout()
    plt.savefig(out_dir / "recall_vs_frequency.png", dpi=150)
    plt.close()

    # Fig. 3: row-normalised confusion matrix for the 10 most confused signs.
    sub_percent, sub_names = confused_families_matrix(preds, targets_np, class_names, top_n=10)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sub_percent, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(sub_names)), sub_names, rotation=45, ha="right")
    ax.set_yticks(range(len(sub_names)), sub_names)
    ax.set_xlabel("Predicted Sign Family")
    ax.set_ylabel("True Sign Family")
    ax.set_title("Confusion matrix, 10 most confused signs (%)")
    for r in range(sub_percent.shape[0]):
        for c in range(sub_percent.shape[1]):
            v = sub_percent[r, c]
            ax.text(c, r, f"{v:.0f}", ha="center", va="center",
                    color="white" if v > 50 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Prediction (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_top10.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
