from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from epigraphnet.config import ClassBalanceConfig
from epigraphnet.data.dataset import (
    build_stratified_splits,
    compute_class_weights,
    load_manifest,
    oversample_rare_classes,
)


def _make_manifest(tmp_path: Path, counts: dict[str, int]) -> Path:
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    rows = []
    i = 0
    for label, n in counts.items():
        for _ in range(n):
            path = crops_dir / f"{i:05d}.png"
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(path)
            rows.append({"crop_path": str(path), "label": label, "tablet_id": f"T{i}"})
            i += 1
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def test_load_manifest_drops_rare_classes(tmp_path):
    manifest_path = _make_manifest(tmp_path, {"MA": 20, "NA": 15, "RARE": 5})
    df, label_to_id = load_manifest(manifest_path, min_samples_to_keep_class=10)
    assert set(label_to_id.keys()) == {"MA", "NA"}
    assert "RARE" not in df["label"].values


def test_build_stratified_splits_preserves_ratios(tmp_path):
    manifest_path = _make_manifest(tmp_path, {"MA": 100, "NA": 100})
    df, _ = load_manifest(manifest_path, min_samples_to_keep_class=10)
    train_df, val_df, test_df = build_stratified_splits(df, 0.70, 0.15, 0.15, seed=0)

    total = len(df)
    assert abs(len(train_df) / total - 0.70) < 0.02
    assert abs(len(val_df) / total - 0.15) < 0.02
    assert abs(len(test_df) / total - 0.15) < 0.02

    # No leakage across splits.
    train_paths = set(train_df["crop_path"])
    val_paths = set(val_df["crop_path"])
    test_paths = set(test_df["crop_path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


def test_oversample_rare_classes_reaches_minimum(tmp_path):
    manifest_path = _make_manifest(tmp_path, {"MA": 100, "RARE": 12})
    df, _ = load_manifest(manifest_path, min_samples_to_keep_class=10)
    train_df, _, _ = build_stratified_splits(df, 0.70, 0.15, 0.15, seed=0)

    class_cfg = ClassBalanceConfig(min_train_samples_per_class=50)
    samples = oversample_rare_classes(train_df, class_cfg, seed=0)

    per_class = {}
    for s in samples:
        per_class[s.label] = per_class.get(s.label, 0) + 1
    assert all(count >= 50 for count in per_class.values())

    synthetic_flags = [s.is_synthetic for s in samples]
    assert any(synthetic_flags)  # rare class should have synthetic copies


def test_compute_class_weights_inverse_frequency():
    labels = [0] * 10 + [1] * 90
    weights = compute_class_weights(labels, num_classes=2)
    assert weights[0] > weights[1]
    # Rare class (10 samples) should get roughly 9x the weight of the
    # frequent class (90 samples).
    assert abs((weights[0] / weights[1]).item() - 9.0) < 1e-3
