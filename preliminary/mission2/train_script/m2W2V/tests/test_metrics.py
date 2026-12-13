import numpy as np

from m2w2v.metrics import classification_metrics, find_best_accuracy_threshold


def test_finds_accuracy_maximizing_threshold() -> None:
    probabilities = np.array([0.10, 0.30, 0.35, 0.80])
    labels = np.array([0, 0, 1, 1])

    threshold, accuracy = find_best_accuracy_threshold(probabilities, labels)

    assert threshold == 0.35
    assert accuracy == 1.0
    assert classification_metrics(probabilities, labels, threshold)["f1"] == 1.0


def test_threshold_handles_tied_scores_as_one_group() -> None:
    probabilities = np.array([0.5, 0.5, 0.1])
    labels = np.array([1, 0, 0])

    threshold, accuracy = find_best_accuracy_threshold(probabilities, labels)

    assert accuracy == 2 / 3
    assert threshold >= 0.5
