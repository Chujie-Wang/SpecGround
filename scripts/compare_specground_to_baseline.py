from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from _bootstrap import add_src_to_path

add_src_to_path()

from evaluate_refcoco import load_prediction_rows, summarize, write_json


SPATIAL_PATTERNS = (
    "left",
    "right",
    "above",
    "below",
    "under",
    "over",
    "behind",
    "front",
    "next to",
    "near",
    "beside",
    "between",
    "on top",
    "bottom",
    "top",
    "左",
    "右",
    "上",
    "下",
    "旁边",
    "中间",
)
ORDINAL_PATTERNS = (
    "first",
    "second",
    "third",
    "fourth",
    "last",
    "leftmost",
    "rightmost",
    "topmost",
    "bottommost",
    "middle",
    "nearest",
    "farthest",
    "第一个",
    "第二个",
    "第三个",
    "最左",
    "最右",
    "中间",
)
COLOR_PATTERNS = (
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "brown",
    "gray",
    "grey",
    "orange",
    "purple",
    "pink",
    "striped",
    "红",
    "蓝",
    "绿",
    "黄",
    "黑",
    "白",
    "棕",
    "灰",
)


def load_rows_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows = load_prediction_rows(path)
    return {str(row["sample_id"]): row for row in rows if row.get("sample_id") is not None}


def as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def as_bool(value: object) -> bool:
    return bool(value)


def detector_backend(row: dict[str, Any], fallback: str) -> str:
    backend = str(row.get("detector_backend") or "").strip()
    if backend:
        return backend
    baseline = str(row.get("baseline") or "").lower()
    for name in ("groundingdino_official", "yoloworld_official", "groundingdino", "yoloworld", "rex"):
        if name in baseline:
            return name
    return fallback


def detector_calls(row: dict[str, Any]) -> int:
    if "detector_calls" in row:
        return int(row.get("detector_calls", 0) or 0)
    return int(row.get("rex_calls", 0) or 0)


def qwen_trace_path(row: dict[str, Any]) -> str | None:
    debug = row.get("selection_debug")
    if isinstance(debug, dict):
        trace = debug.get("qwen_trace_path")
        if trace:
            return str(trace)
    trace = row.get("trace_path")
    return str(trace) if trace else None


def bbox_area(box: object) -> float | None:
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(value) for value in box]
    except Exception:
        return None
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def image_area(image_path: object) -> float | None:
    if not image_path:
        return None
    path = Path(str(image_path))
    if not path.exists():
        return None
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception:
        return None
    return float(width * height)


def contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in patterns)


def case_tags(case: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    query = str(case.get("query") or "")
    if contains_any(query, SPATIAL_PATTERNS):
        tags.append("spatial_relation")
    if contains_any(query, ORDINAL_PATTERNS):
        tags.append("ordinal_expression")
    if contains_any(query, COLOR_PATTERNS):
        tags.append("attribute_mismatch")
    if int(case.get("baseline_proposal_count", 0) or 0) >= 3 or int(case.get("specground_proposal_count", 0) or 0) >= 3:
        tags.append("multi_instance_ambiguity")
    area = bbox_area(case.get("gt_bbox"))
    img_area = image_area(case.get("image_path"))
    if area is not None and img_area and area / img_area <= 0.02:
        tags.append("small_object")
    if str(case.get("baseline_failure_type") or "") in {"SELECTION_ERROR", "PROPOSAL_MISS"}:
        tags.append("same_category_distractor")
    return list(dict.fromkeys(tags))


def infer_dataset_split(dataset_tag: str | None) -> tuple[str | None, str | None, str | None]:
    if not dataset_tag:
        return None, None, None
    match = re.match(r"^(refcocoplus|refcoco|refcocog)_(unc|umd)_(.+)$", dataset_tag)
    if not match:
        return None, None, None
    dataset, split_by, split = match.groups()
    if dataset == "refcocoplus":
        dataset = "refcoco+"
    return dataset, split_by, split


def make_case(
    sample_id: str,
    baseline: dict[str, Any],
    specground: dict[str, Any],
    *,
    dataset: str | None,
    split_by: str | None,
    split: str | None,
    detector_label: str,
) -> dict[str, Any]:
    baseline_correct = as_bool(baseline.get("correct_05"))
    spec_correct = as_bool(specground.get("correct_05"))
    if not baseline_correct and spec_correct:
        case_type = "corrected"
    elif baseline_correct and not spec_correct:
        case_type = "regressed"
    elif baseline_correct and spec_correct:
        case_type = "unchanged_correct"
    else:
        case_type = "unchanged_wrong"
    baseline_iou = as_float(baseline.get("iou"))
    spec_iou = as_float(specground.get("iou"))
    case = {
        "dataset": dataset,
        "split_by": split_by,
        "split": split,
        "sample_id": sample_id,
        "query": specground.get("query") or baseline.get("query"),
        "image_path": specground.get("image_path") or baseline.get("image_path"),
        "gt_bbox": specground.get("gt_bbox") or baseline.get("gt_bbox"),
        "baseline_pred_bbox": baseline.get("pred_bbox"),
        "specground_pred_bbox": specground.get("pred_bbox"),
        "baseline_iou": baseline_iou,
        "specground_iou": spec_iou,
        "iou_delta": spec_iou - baseline_iou,
        "baseline_correct_05": baseline_correct,
        "specground_correct_05": spec_correct,
        "case_type": case_type,
        "detector_backend": detector_backend(specground, detector_backend(baseline, detector_label)),
        "detector_label": detector_label,
        "qwen_calls": int(specground.get("qwen_calls", 0) or 0),
        "rex_calls": int(specground.get("rex_calls", 0) or 0),
        "detector_calls": detector_calls(specground),
        "baseline_failure_type": baseline.get("failure_type"),
        "specground_failure_type": specground.get("failure_type"),
        "failure_type": specground.get("failure_type") or baseline.get("failure_type"),
        "debug_trace_path": qwen_trace_path(specground),
        "baseline_proposal_count": int(baseline.get("proposal_count", 0) or 0),
        "specground_proposal_count": int(specground.get("proposal_count", 0) or 0),
        "termination_reason": specground.get("termination_reason"),
    }
    case["case_tags"] = case_tags(case)
    return case


def select_gallery_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    corrected = [case for case in cases if case["case_type"] == "corrected"]
    regressions = [case for case in cases if case["case_type"] == "regressed"]
    best = [
        case
        for case in corrected
        if as_float(case.get("baseline_iou")) < 0.3 and as_float(case.get("specground_iou")) >= 0.7
    ]
    best = sorted(best, key=lambda case: (as_float(case.get("iou_delta")), as_float(case.get("specground_iou"))), reverse=True)[
        :10
    ]

    representative_targets = [
        "spatial_relation",
        "ordinal_expression",
        "attribute_mismatch",
        "same_category_distractor",
        "small_object",
        "multi_instance_ambiguity",
    ]
    representative: list[dict[str, Any]] = []
    used_ids = {str(case["sample_id"]) for case in best}
    for tag in representative_targets:
        tagged = [
            case
            for case in corrected
            if tag in case.get("case_tags", []) and str(case["sample_id"]) not in used_ids
        ]
        tagged = sorted(tagged, key=lambda case: as_float(case.get("iou_delta")), reverse=True)
        if tagged:
            selected = tagged[0]
            selected = {**selected, "representative_reason": tag}
            representative.append(selected)
            used_ids.add(str(selected["sample_id"]))
        if len(representative) >= 5:
            break

    if len(representative) < 5:
        fallback = [
            case
            for case in sorted(corrected, key=lambda item: as_float(item.get("iou_delta")), reverse=True)
            if str(case["sample_id"]) not in used_ids
        ]
        for case in fallback:
            representative.append({**case, "representative_reason": "high_iou_delta"})
            used_ids.add(str(case["sample_id"]))
            if len(representative) >= 5:
                break

    regression_analysis = sorted(regressions, key=lambda case: as_float(case.get("iou_delta")))[:5]
    return {
        "selection_policy": {
            "best_corrections": "baseline_iou < 0.3, specground_iou >= 0.7, sorted by iou_delta desc",
            "representative_corrections": "one high-delta corrected case per heuristic failure/cue tag",
            "regression_analysis": "largest negative iou_delta among baseline-correct/specground-wrong cases",
            "manual_result_editing": False,
        },
        "best_corrections": best,
        "representative_corrections": representative[:5],
        "regression_analysis": regression_analysis,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-predictions", required=True)
    parser.add_argument("--specground-predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-tag")
    parser.add_argument("--dataset")
    parser.add_argument("--split-by")
    parser.add_argument("--split")
    parser.add_argument("--detector-label", default="detector")
    args = parser.parse_args()

    baseline_path = Path(args.baseline_predictions)
    specground_path = Path(args.specground_predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inferred_dataset, inferred_split_by, inferred_split = infer_dataset_split(args.dataset_tag)
    dataset = args.dataset or inferred_dataset
    split_by = args.split_by or inferred_split_by
    split = args.split or inferred_split

    baseline_by_id = load_rows_by_id(baseline_path)
    spec_by_id = load_rows_by_id(specground_path)
    common_ids = [sample_id for sample_id in baseline_by_id if sample_id in spec_by_id]
    cases = [
        make_case(
            sample_id,
            baseline_by_id[sample_id],
            spec_by_id[sample_id],
            dataset=dataset,
            split_by=split_by,
            split=split,
            detector_label=args.detector_label,
        )
        for sample_id in common_ids
    ]

    counts = Counter(case["case_type"] for case in cases)
    sample_count = len(cases)
    corrected = counts.get("corrected", 0)
    regressed = counts.get("regressed", 0)
    summary = {
        "dataset": dataset,
        "split_by": split_by,
        "split": split,
        "dataset_tag": args.dataset_tag,
        "detector_label": args.detector_label,
        "baseline_predictions": str(baseline_path),
        "specground_predictions": str(specground_path),
        "sample_count": sample_count,
        "baseline_sample_count": len(baseline_by_id),
        "specground_sample_count": len(spec_by_id),
        "matched_sample_count": sample_count,
        "missing_in_specground": sorted(set(baseline_by_id) - set(spec_by_id))[:50],
        "missing_in_baseline": sorted(set(spec_by_id) - set(baseline_by_id))[:50],
        "corrected_count": corrected,
        "regressed_count": regressed,
        "unchanged_correct_count": counts.get("unchanged_correct", 0),
        "unchanged_wrong_count": counts.get("unchanged_wrong", 0),
        "net_gain": corrected - regressed,
        "correction_rate": corrected / sample_count if sample_count else 0.0,
        "regression_rate": regressed / sample_count if sample_count else 0.0,
        "delta_acc": (corrected - regressed) / sample_count if sample_count else 0.0,
        "case_type_counts": dict(counts),
        "baseline_metrics": summarize([baseline_by_id[sample_id] for sample_id in common_ids]),
        "specground_metrics": summarize([spec_by_id[sample_id] for sample_id in common_ids]),
    }
    summary["metric_delta"] = {
        "acc_at_05": as_float(summary["specground_metrics"].get("acc_at_05"))
        - as_float(summary["baseline_metrics"].get("acc_at_05")),
        "mean_iou": as_float(summary["specground_metrics"].get("mean_iou"))
        - as_float(summary["baseline_metrics"].get("mean_iou")),
        "proposal_recall_at_05": as_float(summary["specground_metrics"].get("proposal_recall_at_05"))
        - as_float(summary["baseline_metrics"].get("proposal_recall_at_05")),
    }

    write_json(output_dir / "comparison_summary.json", summary)
    with (output_dir / "correction_regression_cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
    write_json(output_dir / "case_gallery_manifest.json", select_gallery_cases(cases))
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
