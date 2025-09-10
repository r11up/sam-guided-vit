import numpy as np
import torch

from epigraphnet.metrics import (
    confused_families_matrix,
    per_class_precision_recall,
    spearman_frequency_correlation,
    top_confused_pairs,
    topk_accuracy_macro,
)


def test_topk_accuracy_macro_perfect_predictions():
    targets = torch.tensor([0, 1, 2, 3])
    logits = torch.eye(4) * 10.0  # argmax(logits[i]) == i
    acc = topk_accuracy_macro(logits, targets, ks=(1, 3))
    assert acc[1] == 1.0
    assert acc[3] == 1.0


def test_topk_accuracy_macro_balances_rare_and_frequent_classes():
    # Class 0 has 3 samples (2 correct), class 1 has 1 sample (correct).
    # Micro top-1 would be 3/4 = 0.75; macro should average per-class
    # accuracy (2/3 and 1/1) => (0.667 + 1.0) / 2 = 0.833.
    targets = torch.tensor([0, 0, 0, 1])
    logits = torch.tensor(
        [
            [10.0, 0.0],
            [10.0, 0.0],
            [0.0, 10.0],  # wrong: predicts class 1
            [0.0, 10.0],
        ]
    )
    acc = topk_accuracy_macro(logits, targets, ks=(1,))
    assert abs(acc[1] - 0.8333) < 1e-3


def test_topk_accuracy_macro_clamps_k_beyond_num_classes():
    # Regression: with fewer classes than max(ks), topk must clamp instead
    # of raising "selected index k out of range".
    targets = torch.tensor([0, 1, 0, 1])
    logits = torch.tensor([[2.0, 1.0], [1.0, 2.0], [2.0, 1.0], [1.0, 2.0]])
    acc = topk_accuracy_macro(logits, targets, ks=(1, 3, 5))
    assert acc[1] == 1.0
    assert acc[3] == 1.0  # every label is within the (clamped) top-2
    assert acc[5] == 1.0


def test_per_class_precision_recall_and_spearman():
    preds = np.array([0, 0, 1, 1, 2])
    targets = np.array([0, 0, 1, 2, 2])
    precision, recall, support = per_class_precision_recall(preds, targets, num_classes=3)
    assert len(precision) == 3
    assert support.sum() == 5

    rho = spearman_frequency_correlation(support, precision, recall)
    assert "precision_rho" in rho and "recall_rho" in rho


def test_top_confused_pairs_excludes_diagonal():
    preds = np.array([1, 0, 1, 1])
    targets = np.array([0, 0, 0, 1])
    pairs = top_confused_pairs(preds, targets, class_names=["A", "B"], top_n=5)
    assert ("A", "B", 2) in pairs
    assert all(true_name != pred_name for true_name, pred_name, _ in pairs)


def test_confused_families_matrix_row_normalised():
    # Class A: 2 correct, 2 predicted as B => row [50, 50].
    # Class B: always correct. Class C: never involved in errors.
    preds = np.array([0, 0, 1, 1, 1, 1, 2, 2])
    targets = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    matrix, names = confused_families_matrix(
        preds, targets, class_names=["A", "B", "C"], top_n=2
    )
    assert names == ["A", "B"]  # highest off-diagonal error mass
    np.testing.assert_allclose(matrix[0], [50.0, 50.0])
    np.testing.assert_allclose(matrix[1], [0.0, 100.0])
    np.testing.assert_allclose(matrix.sum(axis=1), [100.0, 100.0])


def test_confused_families_matrix_perfect_classifier_falls_back():
    preds = np.array([0, 1, 2, 0, 1, 2])
    targets = np.array([0, 1, 2, 0, 1, 2])
    matrix, names = confused_families_matrix(
        preds, targets, class_names=["A", "B", "C"], top_n=2
    )
    assert len(names) == 2
    np.testing.assert_allclose(np.diag(matrix), [100.0, 100.0])
