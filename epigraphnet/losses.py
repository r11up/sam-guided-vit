"""Inverse-frequency weighted cross-entropy loss (Section II-C).

We address severe class imbalance via class-specific inverse-frequency
weighting of the cross-entropy loss, so that gradient updates for rare
classes are amplified proportionally and loss is not dominated by the
10-20 most frequent administrative signs.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def build_inverse_frequency_criterion(
    class_weights: Optional[torch.Tensor] = None, label_smoothing: float = 0.0
) -> nn.Module:
    """Weighted CE. Pass class_weights=None for the unweighted ablation
    (scripts/train.py --no-class-weighting) or for evaluation-only use."""
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
