from __future__ import annotations

from specground.schemas.geometry import BoundingBox, iou


def acc_at_05(predictions: list[BoundingBox | None], targets: list[BoundingBox]) -> float:
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length")
    if not targets:
        return 0.0
    return sum(1 for pred, gt in zip(predictions, targets, strict=True) if pred and iou(pred, gt) >= 0.5) / len(targets)


def mean_iou(predictions: list[BoundingBox | None], targets: list[BoundingBox]) -> float:
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length")
    if not targets:
        return 0.0
    return sum(iou(pred, gt) if pred else 0.0 for pred, gt in zip(predictions, targets, strict=True)) / len(targets)


def proposal_recall_at_05(proposals: list[list[BoundingBox]], targets: list[BoundingBox]) -> float:
    if len(proposals) != len(targets):
        raise ValueError("proposals and targets must have the same length")
    if not targets:
        return 0.0
    hits = 0
    for boxes, gt in zip(proposals, targets, strict=True):
        if max((iou(box, gt) for box in boxes), default=0.0) >= 0.5:
            hits += 1
    return hits / len(targets)
