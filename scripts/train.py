#!/usr/bin/env python
"""Train EpigraphNet (ViT-B/16) or any baseline backbone (Section III-D, IV-A).

Examples:
    # Full EpigraphNet (ViT-B/16 on SAM2-segmented crops), paper defaults:
    python scripts/train.py --manifest data/processed/manifest.csv --backbone vit

    # Crop-only ablation (no SAM2, Section IV-D): point --manifest at a
    # manifest built with `prepare_dataset.py --skip-sam2`.
    python scripts/train.py --manifest data/processed_cropsonly/manifest.csv --backbone vit

    # Modern backbone baseline:
    python scripts/train.py --manifest data/processed/manifest.csv --backbone swin_base

    # Ablate inverse-frequency class weighting (Section IV-D):
    python scripts/train.py --manifest data/processed/manifest.csv --backbone vit --no-class-weighting
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running without `pip install -e .`

from epigraphnet.config import EpigraphNetConfig
from epigraphnet.data.dataset import build_datasets
from epigraphnet.engine import (
    build_optimizer,
    build_warmup_cosine_scheduler,
    evaluate,
    set_seed,
    train_one_epoch,
)
from epigraphnet.losses import build_inverse_frequency_criterion
from epigraphnet.models.baselines import BASELINE_REGISTRY, build_baseline
from epigraphnet.models.vit_classifier import build_vit_classifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", default=None, help="Optional YAML overriding configs/default.yaml values.")
    p.add_argument("--backbone", default="vit", choices=["vit", *sorted(BASELINE_REGISTRY)])
    p.add_argument("--output-dir", default="outputs/run")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--no-class-weighting", action="store_true", help="Ablation: uniform CE loss instead of inverse-frequency weighting.")
    p.add_argument("--seed", type=int, default=None, help="Random seed (paper reports mean +/- std over 3 seeded runs).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = EpigraphNetConfig.from_yaml(args.config) if args.config else EpigraphNetConfig()
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.batch_size:
        cfg.train.batch_size = args.batch_size
    if args.lr:
        cfg.train.lr = args.lr
    if args.seed is not None:
        cfg.train.seed = args.seed
    set_seed(cfg.train.seed)

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size = cfg.vit.image_size if args.backbone == "vit" else 224
    data = build_datasets(args.manifest, cfg.train, cfg.class_balance, image_size=image_size)
    num_classes = len(data["label_to_id"])
    cfg.vit.num_classes = num_classes

    train_loader = DataLoader(
        data["train"], batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=cfg.train.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        data["val"], batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers,
    )
    test_loader = DataLoader(
        data["test"], batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers,
    )

    if args.backbone == "vit":
        model = build_vit_classifier(cfg.vit)
    else:
        model = build_baseline(args.backbone, num_classes)
    model = model.to(device)

    class_weights = None if args.no_class_weighting else data["class_weights"].to(device)
    criterion = build_inverse_frequency_criterion(class_weights)

    optimizer = build_optimizer(model, cfg.train)
    scheduler = build_warmup_cosine_scheduler(optimizer, cfg.train, steps_per_epoch=len(train_loader))
    use_amp = cfg.train.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_top1 = 0.0
    history = []
    for epoch in range(cfg.train.epochs):
        train_stats = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, scaler,
            log_prefix=f"epoch {epoch+1}/{cfg.train.epochs}",
        )
        val_stats = evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_stats.loss,
                "train_top1": train_stats.top1,
                "val_loss": val_stats["loss"],
                "val_top1": val_stats["top1"],
                "val_top3": val_stats["top3"],
                "val_top5": val_stats["top5"],
            }
        )
        print(
            f"epoch {epoch+1:03d} | train_loss {train_stats.loss:.4f} top1 {train_stats.top1:.4f} "
            f"| val_loss {val_stats['loss']:.4f} top1 {val_stats['top1']:.4f} top5 {val_stats['top5']:.4f}"
        )

        if val_stats["top1"] > best_val_top1:
            best_val_top1 = val_stats["top1"]
            torch.save(
                {"model_state": model.state_dict(), "label_to_id": data["label_to_id"], "config": cfg.vit.__dict__},
                out_dir / "best.pt",
            )

    test_stats = evaluate(model, test_loader, criterion, device)
    print(f"TEST | top1 {test_stats['top1']:.4f} top3 {test_stats['top3']:.4f} top5 {test_stats['top5']:.4f}")

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump({k: v for k, v in test_stats.items() if k not in ("logits", "targets")}, f, indent=2)


if __name__ == "__main__":
    main()
