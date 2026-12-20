from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from _bootstrap import add_src_to_path

add_src_to_path()

from specground.evaluation.metrics import acc_at_05, mean_iou, proposal_recall_at_05
from specground.schemas.geometry import BoundingBox


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_prediction_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    predictions: list[BoundingBox | None] = []
    targets: list[BoundingBox] = []
    proposals: list[list[BoundingBox]] = []
    latencies: list[float] = []
    failures = Counter()
    terminations = Counter()
    qwen_calls = []
    rex_calls = []
    detector_calls = []
    steps = []
    for row in rows:
        pred = row.get("pred_bbox")
        gt = row.get("gt_bbox")
        if gt is None:
            continue
        predictions.append(BoundingBox.from_xyxy(pred) if pred else None)
        targets.append(BoundingBox.from_xyxy(gt))
        proposals.append([BoundingBox.from_xyxy(box) for box in row.get("proposal_boxes", [])])
        if row.get("latency_seconds") is not None:
            latencies.append(float(row["latency_seconds"]))
        failures[str(row.get("failure_type"))] += 1
        terminations[str(row.get("termination_reason"))] += 1
        qwen_calls.append(int(row.get("qwen_calls", 0)))
        rex_calls.append(int(row.get("rex_calls", 0)))
        if "detector_calls" in row:
            detector_calls.append(int(row.get("detector_calls", 0) or 0))
        steps.append(int(row.get("steps", 0)))
    if not targets:
        return {"sample_count": 0}
    summary = {
        "sample_count": len(targets),
        "acc_at_05": acc_at_05(predictions, targets),
        "mean_iou": mean_iou(predictions, targets),
        "proposal_recall_at_05": proposal_recall_at_05(proposals, targets),
        "avg_qwen_calls": sum(qwen_calls) / len(qwen_calls),
        "avg_rex_calls": sum(rex_calls) / len(rex_calls),
        "avg_steps": sum(steps) / len(steps),
        "failure_counts": dict(failures),
        "termination_counts": dict(terminations),
        "latency_seconds": {
            "mean": sum(latencies) / len(latencies) if latencies else None,
            "median": median(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
    }
    if detector_calls:
        summary["avg_detector_calls"] = sum(detector_calls) / len(detector_calls)
    return summary


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
