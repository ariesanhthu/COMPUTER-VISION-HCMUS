from __future__ import annotations

import torch


def compute_single_label_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Compute accuracy for single-label classification.

    Args:
        logits: Model logits.
        targets: Ground-truth class indices.

    Returns:
        A dictionary containing the accuracy score.

    Raises:
        None.
    """

    predictions = torch.argmax(logits, dim=1)
    accuracy = (predictions == targets).float().mean().item()
    return {"accuracy": accuracy}


def compute_multi_label_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    """Compute exact match and macro-F1 for multi-label classification.

    Args:
        logits: Model logits.
        targets: Ground-truth binary labels.
        threshold: Sigmoid threshold for positive predictions.

    Returns:
        A dictionary containing exact match and macro-F1.

    Raises:
        None.
    """

    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= threshold).float()

    exact_match = (predictions == targets).all(dim=1).float().mean().item()
    true_positive = (predictions * targets).sum(dim=0)
    false_positive = (predictions * (1.0 - targets)).sum(dim=0)
    false_negative = ((1.0 - predictions) * targets).sum(dim=0)

    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)
    f1 = (2.0 * precision * recall) / (precision + recall + 1e-8)
    macro_f1 = f1.mean().item()

    return {"exact_match": exact_match, "macro_f1": macro_f1}
