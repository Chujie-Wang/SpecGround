from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


SPLITS = (
    ("refcoco", "unc", "val", "refcoco_unc_val"),
    ("refcoco", "unc", "testA", "refcoco_unc_testA"),
    ("refcoco", "unc", "testB", "refcoco_unc_testB"),
    ("refcoco+", "unc", "val", "refcocoplus_unc_val"),
    ("refcoco+", "unc", "testA", "refcocoplus_unc_testA"),
    ("refcoco+", "unc", "testB", "refcocoplus_unc_testB"),
    ("refcocog", "umd", "val", "refcocog_umd_val"),
    ("refcocog", "umd", "test", "refcocog_umd_test"),
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists() or not path.stat().st_size:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def complete_run(run_dir: Path) -> bool:
    metrics = load_json(run_dir / "metrics.json")
    sample_count = int(metrics.get("sample_count", 0) or 0)
    return sample_count > 0 and count_lines(run_dir / "predictions.jsonl") == sample_count


def fmt(value: object) -> object:
    if isinstance(value, float):
        return round(value, 6)
    return value


def row_for(
    *,
    dataset: str,
    split_by: str,
    split: str,
    tag: str,
    method: str,
    run_dir: Path,
    baseline_method: str | None = None,
) -> dict[str, object]:
    metrics = load_json(run_dir / "metrics.json")
    verifier = load_json(run_dir / "verifier_manifest.json")
    comparison = load_json(run_dir / "comparison" / "comparison_summary.json")
    latency = metrics.get("latency_seconds") if isinstance(metrics.get("latency_seconds"), dict) else {}
    return {
        "dataset": dataset,
        "split_by": split_by,
        "split": split,
        "tag": tag,
        "method": method,
        "baseline_method": baseline_method,
        "run_dir": str(run_dir),
        "complete": complete_run(run_dir),
        "sample_count": metrics.get("sample_count"),
        "acc_at_05": fmt(metrics.get("acc_at_05")),
        "mean_iou": fmt(metrics.get("mean_iou")),
        "proposal_recall_at_05": fmt(metrics.get("proposal_recall_at_05")),
        "avg_qwen_calls": fmt(metrics.get("avg_qwen_calls")),
        "avg_rex_calls": fmt(metrics.get("avg_rex_calls")),
        "avg_detector_calls": fmt(metrics.get("avg_detector_calls")),
        "latency_mean": fmt(latency.get("mean") if isinstance(latency, dict) else None),
        "latency_median": fmt(latency.get("median") if isinstance(latency, dict) else None),
        "failure_counts": json.dumps(metrics.get("failure_counts", {}), sort_keys=True),
        "termination_counts": json.dumps(metrics.get("termination_counts", {}), sort_keys=True),
        "changed": verifier.get("changed"),
        "eligible_verifier_count": verifier.get("eligible_verifier_count"),
        "qwen_calls_used": verifier.get("qwen_calls_used"),
        "corrected_count": comparison.get("corrected_count"),
        "regressed_count": comparison.get("regressed_count"),
        "unchanged_correct_count": comparison.get("unchanged_correct_count"),
        "unchanged_wrong_count": comparison.get("unchanged_wrong_count"),
        "net_gain": comparison.get("net_gain"),
        "correction_rate": fmt(comparison.get("correction_rate")),
        "regression_rate": fmt(comparison.get("regression_rate")),
        "delta_acc": fmt(comparison.get("delta_acc") or verifier.get("delta_acc_at_05")),
    }


def matrix_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    rex_root = Path(args.rex_root)
    gdino_root = Path(args.groundingdino_root)
    yolo_root = Path(args.yoloworld_root)
    rows: list[dict[str, object]] = []
    for dataset, split_by, split, tag in SPLITS:
        rows.extend(
            [
                row_for(
                    dataset=dataset,
                    split_by=split_by,
                    split=split,
                    tag=tag,
                    method="Rex-Omni baseline",
                    run_dir=rex_root / tag / "rex_direct",
                ),
                row_for(
                    dataset=dataset,
                    split_by=split_by,
                    split=split,
                    tag=tag,
                    method="SpecGround(Rex-Omni)",
                    baseline_method="Rex-Omni baseline",
                    run_dir=rex_root / tag / "specground",
                ),
                row_for(
                    dataset=dataset,
                    split_by=split_by,
                    split=split,
                    tag=tag,
                    method="GroundingDINO-T baseline",
                    run_dir=gdino_root / tag / "detector_direct",
                ),
                row_for(
                    dataset=dataset,
                    split_by=split_by,
                    split=split,
                    tag=tag,
                    method="SpecGround(GroundingDINO-T)",
                    baseline_method="GroundingDINO-T baseline",
                    run_dir=gdino_root / tag / "specground",
                ),
                row_for(
                    dataset=dataset,
                    split_by=split_by,
                    split=split,
                    tag=tag,
                    method="YOLO-World baseline",
                    run_dir=yolo_root / tag / "detector_direct",
                ),
                row_for(
                    dataset=dataset,
                    split_by=split_by,
                    split=split,
                    tag=tag,
                    method="SpecGround(YOLO-World)",
                    baseline_method="YOLO-World baseline",
                    run_dir=yolo_root / tag / "specground",
                ),
            ]
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rex-root", default="outputs/runs/refcoco_rex")
    parser.add_argument("--groundingdino-root", default="outputs/runs/refcoco_groundingdino_t")
    parser.add_argument("--yoloworld-root", default="outputs/runs/refcoco_yoloworld_v2s")
    parser.add_argument("--output-json", default="outputs/runs/refcoco_matrix/matrix_summary.json")
    parser.add_argument("--output-csv", default="outputs/runs/refcoco_matrix/matrix_summary.csv")
    args = parser.parse_args()

    rows = matrix_rows(args)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(rows, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
