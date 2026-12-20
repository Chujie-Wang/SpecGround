from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

from PIL import Image

from _bootstrap import add_src_to_path

add_src_to_path()

from evaluate_refcoco import load_completed_ids, load_prediction_rows, summarize, write_json
from specground.config import load_config, save_resolved_config
from specground.data.refcoco import RefCOCODataset
from specground.perception.rex_omni import RexOmniTool
from specground.query.category_inference import infer_coco_categories, infer_coco_category
from specground.schemas.geometry import BoundingBox, iou


def selected_baseline_rows(rows: list[dict[str, object]], selection: str) -> list[dict[str, object]]:
    by_id = {str(row["sample_id"]): row for row in rows}
    selected: list[dict[str, object]] = []
    for row in by_id.values():
        correct = bool(row.get("correct_05"))
        proposal_hit = bool(row.get("proposal_recall_05"))
        if selection == "incorrect" and not correct:
            selected.append(row)
        elif selection == "proposal_miss" and not proposal_hit:
            selected.append(row)
        elif selection == "all":
            selected.append(row)
    return sorted(selected, key=lambda row: int(row["sample_index"]))


def phrases_for(sample_query: str, sample_category: str | None, phrase_mode: str) -> list[str]:
    category = (sample_category or "").strip()
    if phrase_mode == "oracle_category":
        return [category] if category else [sample_query]
    if phrase_mode == "query_and_oracle_category":
        phrases = [sample_query]
        if category and category != sample_query:
            phrases.append(category)
        return phrases
    if phrase_mode == "lexical_category":
        inferred = infer_coco_category(sample_query)
        return [inferred] if inferred else []
    if phrase_mode == "lexical_categories":
        return infer_coco_categories(sample_query, max_categories=6)
    raise ValueError(f"Unknown phrase mode: {phrase_mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="refcoco")
    parser.add_argument("--split-by", default="unc")
    parser.add_argument("--split", default="val")
    parser.add_argument("--baseline-predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection", choices=["incorrect", "proposal_miss", "all"], default="incorrect")
    parser.add_argument(
        "--phrase-mode",
        choices=["oracle_category", "query_and_oracle_category", "lexical_category", "lexical_categories"],
        default="oracle_category",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")

    config = load_config(args.config)
    config.refcoco.dataset = args.dataset
    config.refcoco.split_by = args.split_by
    config.refcoco.split = args.split

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    completed_path = output_dir / "completed_ids.txt"
    latency_path = output_dir / "latency.csv"
    save_resolved_config(config, output_dir / "config.resolved.yaml")

    baseline_rows = load_prediction_rows(Path(args.baseline_predictions))
    selected_rows = selected_baseline_rows(baseline_rows, args.selection)
    if args.max_samples is not None:
        selected_rows = selected_rows[: args.max_samples]
    selected_rows = [
        row for row in selected_rows if int(row["sample_index"]) % args.num_shards == args.shard_index
    ]
    selected_ids = {str(row["sample_id"]) for row in selected_rows}

    dataset = RefCOCODataset(
        config.paths.refcoco_root,
        dataset=args.dataset,
        split_by=args.split_by,
        split=args.split,
        coco_images_root=config.paths.coco_images_root or config.paths.refcoco_root,
    )
    sample_by_id = {sample.sample_id: sample for sample in dataset.iter_samples()}
    missing = sorted(selected_ids - set(sample_by_id))
    if missing:
        raise ValueError(f"Missing selected samples in dataset, e.g. {missing[:3]}")

    write_json(
        output_dir / "recovery_manifest.json",
        {
            "baseline_predictions": args.baseline_predictions,
            "baseline_rows": len(baseline_rows),
            "selected_rows": len(selected_rows),
            "selection": args.selection,
            "phrase_mode": args.phrase_mode,
            "uses_eval_category_for_phrases": args.phrase_mode in {"oracle_category", "query_and_oracle_category"},
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "python": shutil.which("python"),
        },
    )

    if not args.resume:
        predictions_path.write_text("", encoding="utf-8")
        completed_path.write_text("", encoding="utf-8")
        latency_path.write_text("", encoding="utf-8")
    completed = load_completed_ids(completed_path) if args.resume else set()

    print(f"Baseline rows: {len(baseline_rows)}")
    print(f"Selected rows: {len(selected_rows)}")
    print(f"Phrase mode: {args.phrase_mode}")
    if args.num_shards > 1:
        print(f"Shard: {args.shard_index}/{args.num_shards}")
    print(f"Output: {output_dir}")

    tool = RexOmniTool(config.rex)
    with predictions_path.open("a", encoding="utf-8") as pred_file, completed_path.open(
        "a", encoding="utf-8"
    ) as done_file, latency_path.open("a", encoding="utf-8", newline="") as latency_file:
        latency_writer = csv.DictWriter(
            latency_file,
            fieldnames=["sample_id", "latency_seconds", "qwen_calls", "rex_calls", "steps", "termination_reason"],
        )
        if latency_path.stat().st_size == 0:
            latency_writer.writeheader()
        for pos, baseline_row in enumerate(selected_rows, start=1):
            sample_id = str(baseline_row["sample_id"])
            if sample_id in completed:
                continue
            sample = sample_by_id[sample_id]
            phrases = phrases_for(sample.query, sample.category, args.phrase_mode)
            started = time.monotonic()
            proposals = []
            warnings = []
            termination_reason = "rex_recovery"
            try:
                image = Image.open(sample.image_path).convert("RGB")
                if phrases:
                    result = tool.detect(
                        image,
                        phrases,
                        call_context={
                            "baseline": "rex_recovery_upper_bound",
                            "phrase_mode": args.phrase_mode,
                        },
                    )
                    proposals = result.proposals
                else:
                    termination_reason = "no_inferred_category"
            except Exception as exc:
                termination_reason = "rex_error"
                warnings.append(str(exc))
            latency_seconds = time.monotonic() - started

            proposal_boxes = [proposal.bbox for proposal in proposals]
            proposal_phrases = [proposal.phrase for proposal in proposals]
            pred_bbox = proposal_boxes[0] if proposal_boxes else None
            pred_iou = iou(pred_bbox, sample.gt_bbox) if pred_bbox else 0.0
            max_proposal_iou = max((iou(box, sample.gt_bbox) for box in proposal_boxes), default=0.0)
            failure_type = None
            if pred_bbox is None:
                failure_type = "REX_EMPTY"
            elif pred_iou < 0.5 and max_proposal_iou < 0.5:
                failure_type = "PROPOSAL_MISS"
            row = {
                "sample_index": int(baseline_row["sample_index"]),
                "sample_id": sample.sample_id,
                "image_id": sample.image_id,
                "image_path": sample.image_path,
                "query": sample.query,
                "category": sample.category,
                "phrases": phrases,
                "pred_bbox": pred_bbox.to_xyxy() if pred_bbox else None,
                "gt_bbox": sample.gt_bbox.to_xyxy(),
                "iou": pred_iou,
                "correct_05": pred_iou >= 0.5,
                "max_proposal_iou": max_proposal_iou,
                "proposal_recall_05": max_proposal_iou >= 0.5,
                "proposal_boxes": [box.to_xyxy() for box in proposal_boxes],
                "proposal_phrases": proposal_phrases,
                "proposal_count": len(proposal_boxes),
                "qwen_calls": 0,
                "rex_calls": 1,
                "steps": 1,
                "termination_reason": termination_reason,
                "failure_type": failure_type,
                "trace_path": None,
                "latency_seconds": latency_seconds,
                "warnings": warnings,
                "baseline_iou": baseline_row.get("iou"),
                "baseline_correct_05": baseline_row.get("correct_05"),
                "baseline_pred_bbox": baseline_row.get("pred_bbox"),
                "baseline_proposal_boxes": baseline_row.get("proposal_boxes"),
            }
            pred_file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            pred_file.flush()
            done_file.write(sample_id + "\n")
            done_file.flush()
            latency_writer.writerow(
                {
                    "sample_id": sample_id,
                    "latency_seconds": latency_seconds,
                    "qwen_calls": 0,
                    "rex_calls": 1,
                    "steps": 1,
                    "termination_reason": termination_reason,
                }
            )
            latency_file.flush()
            if not args.quiet:
                print(
                    f"[{pos}/{len(selected_rows)}] {sample_id} "
                    f"IoU={pred_iou:.3f} propIoU={max_proposal_iou:.3f} props={len(proposal_boxes)} "
                    f"lat={latency_seconds:.1f}s"
                )

    rows = load_prediction_rows(predictions_path)
    metrics = summarize(rows)
    write_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
