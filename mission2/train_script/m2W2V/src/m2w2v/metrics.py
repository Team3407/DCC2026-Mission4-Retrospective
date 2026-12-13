from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from transformers import EvalPrediction


def positive_probabilities(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp[:, 1] / exp.sum(axis=-1)


def find_best_accuracy_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if probabilities.size == 0 or probabilities.size != labels.size:
        raise ValueError("Probabilities and labels must be non-empty and have equal length")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1")

    order = np.argsort(-probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]
    positive_prefix = np.cumsum(sorted_labels)
    total_negatives = int((labels == 0).sum())

    boundaries = np.flatnonzero(np.r_[sorted_probabilities[1:] != sorted_probabilities[:-1], True])
    best_threshold = float(np.nextafter(sorted_probabilities[0], np.inf))
    best_correct = total_negatives

    for boundary in boundaries:
        predicted_positive = int(boundary + 1)
        true_positive = int(positive_prefix[boundary])
        false_positive = predicted_positive - true_positive
        correct = true_positive + total_negatives - false_positive
        threshold = float(sorted_probabilities[boundary])
        if correct > best_correct or (
            correct == best_correct and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_correct = correct
            best_threshold = threshold

    return best_threshold, best_correct / labels.size


def classification_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "accuracy": float((predictions == labels).mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
    }
    if np.unique(labels).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities))
    return metrics


def compute_optimized_metrics(prediction: EvalPrediction) -> dict[str, float]:
    logits = (
        prediction.predictions[0]
        if isinstance(prediction.predictions, tuple)
        else prediction.predictions
    )
    probabilities = positive_probabilities(logits)
    threshold, _ = find_best_accuracy_threshold(probabilities, prediction.label_ids)
    return classification_metrics(probabilities, prediction.label_ids, threshold)
