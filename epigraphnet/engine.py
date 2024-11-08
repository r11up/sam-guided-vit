"""Training / evaluation loops (Section IV-A).

AdamW (weight_decay=0.01) at 1e-4 cosine-annealed learning rate over 50
epochs (5 warmup), batch size 32, FP16 mixed precision.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import TrainConfig
from .metrics import topk_accuracy_macro


def set_seed(seed: int) -> None:
    """Seed python/numpy/torch for reproducible runs (the paper reports
    mean +/- std over 3 seeded runs, Section IV-D)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, train_cfg: TrainConfig) -> Optimizer:
    return AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)


def build_warmup_cosine_scheduler(
    optimizer: Optimizer, train_cfg: TrainConfig, steps_per_epoch: int
) -> LambdaLR:
    warmup_steps = train_cfg.warmup_epochs * steps_per_epoch
    total_steps = train_cfg.epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, lr_lambda)


@dataclass
class EpochStats:
    loss: float
    top1: float
    top3: float
    top5: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional["torch.amp.GradScaler"] = None,
    log_prefix: str = "train",
) -> EpochStats:
    model.train()
    running_loss = 0.0
    seen = 0
    all_logits, all_targets = [], []
    use_amp = scaler is not None and scaler.is_enabled() and device.type == "cuda"

    pbar = tqdm(loader, desc=log_prefix, leave=False)
    for images, targets in pbar:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        scheduler.step()

        running_loss += loss.item() * images.size(0)
        seen += images.size(0)
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(targets.detach().cpu())
        pbar.set_postfix(loss=loss.item())

    if seen == 0:
        raise RuntimeError(
            "Training epoch saw no batches -- dataset smaller than batch_size "
            "with drop_last=True. Reduce batch_size or add data."
        )
    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    acc = topk_accuracy_macro(all_logits, all_targets, ks=(1, 3, 5))
    return EpochStats(
        loss=running_loss / seen,
        top1=acc[1],
        top3=acc[3],
        top5=acc[5],
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    running_loss = 0.0
    all_logits, all_targets = [], []

    for images, targets in tqdm(loader, desc="eval", leave=False):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(targets.detach().cpu())

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    acc = topk_accuracy_macro(all_logits, all_targets, ks=(1, 3, 5))

    return {
        "loss": running_loss / len(loader.dataset),
        "top1": acc[1],
        "top3": acc[3],
        "top5": acc[5],
        "logits": all_logits,
        "targets": all_targets,
    }
