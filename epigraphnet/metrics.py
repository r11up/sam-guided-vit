"""Evaluation metrics (Section IV-B, IV-C): macro-averaged top-k accuracy,
per-class precision/recall, Spearman rho between sign frequency and
per-class performance, and confusion-matrix-based confused-pair analysis.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def topk_accuracy_macro(
    logits: torch.Tensor, targets: torch.Tensor, ks: Sequence[int] = (1, 3, 5)
) -> Dict[int, float]:
    """Macro-averaged top-k accuracy: per-class top-k hit rate, averaged
    across classes, to avoid bias toward frequent administrative signs
    (Section IV-B).
    """
    num_classes = logits.size(1)
    max_k = min(max(ks), num_classes)
    _, topk_preds = logits.topk(max_k, dim=1, largest=True, sorted=True)  # (N, max_k)
    targets_np = targets.cpu().numpy()
    topk_preds_np = topk_preds.cpu().numpy()

    per_class_hits: Dict[int, Dict[int, List[int]]] = {k: defaultdict(list) for k in ks}
    for i, label in enumerate(targets_np):
        for k in ks:
            effective_k = min(k, max_k)
            hit = int(label in topk_preds_np[i, :effective_k])
            per_class_hits[k][int(label)].append(hit)

    results = {}
    for k in ks:
        class_means = [np.mean(hits) for hits in per_class_hits[k].values()]
        results[k] = float(np.mean(class_means)) if class_means else 0.0
    return results


def per_class_precision_recall(
    preds: np.ndarray, targets: np.ndarray, num_classes: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (precision, recall, support) arrays of length num_classes."""
    precision, recall, _f1, support = precision_recall_fscore_support(
        targets, preds, labels=list(range(num_classes)), zero_division=0
    )
    return precision, recall, support


def spearman_frequency_correlation(
    class_counts: np.ndarray, precision: np.ndarray, recall: np.ndarray
) -> Dict[str, float]:
    """Spearman rho between sign frequency and per-class precision/recall
    (Table II). Lower |rho| indicates more frequency-independent, balanced
    recognition.
    """
    prec_rho, _ = spearmanr(class_counts, precision)
    rec_rho, _ = spearmanr(class_counts, recall)
    return {"precision_rho": float(prec_rho), "recall_rho": float(rec_rho)}


def top_confused_pairs(
    preds: np.ndarray, targets: np.ndarray, class_names: List[str], top_n: int = 10
) -> List[Tuple[str, str, int]]:
    """Top-N most confused (true, predicted) class pairs off the diagonal
    (Fig. 3).
    """
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    np.fill_diagonal(cm, 0)
    flat_indices = np.dstack(np.unravel_index(np.argsort(cm, axis=None)[::-1], cm.shape))[0]

    pairs = []
    seen = set()
    for true_idx, pred_idx in flat_indices:
        count = cm[true_idx, pred_idx]
        if count == 0:
            break
        key = (true_idx, pred_idx)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((class_names[true_idx], class_names[pred_idx], int(count)))
        if len(pairs) >= top_n:
            break
    return pairs


def confused_families_matrix(
    preds: np.ndarray, targets: np.ndarray, class_names: List[str], top_n: int = 10
) -> Tuple[np.ndarray, List[str]]:
    """Row-normalised confusion submatrix over the `top_n` classes with the
    highest off-diagonal error mass, mirroring Fig. 3 ("confusion matrix for
    the 10 most confused sign pairs", values in % of each true class).

    Returns (matrix_percent, selected_class_names) where matrix_percent[i, j]
    is the percentage of true-class-i test samples predicted as class j,
    restricted to the selected classes.
    """
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    error_mass = off_diag.sum(axis=1) + off_diag.sum(axis=0)
    selected = np.argsort(-error_mass)[:top_n]
    selected = selected[error_mass[selected] > 0]
    if len(selected) == 0:  # perfect classifier: fall back to most frequent classes
        selected = np.argsort(-cm.sum(axis=1))[:top_n]

    sub = cm[np.ix_(selected, selected)].astype(np.float64)
    row_sums = sub.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    sub_percent = 100.0 * sub / row_sums
    return sub_percent, [class_names[i] for i in selected]


def mean_recall(recall: np.ndarray) -> float:
    return float(np.mean(recall))
