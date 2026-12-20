from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

from _bootstrap import add_src_to_path

add_src_to_path()

from evaluate_refcoco import load_completed_ids, load_prediction_rows, summarize, write_json
from specground.config import load_config, save_resolved_config
from specground.data.refcoco import RefCOCODataset
from specground.perception.base import PerceptionProposal, PerceptionTool
from specground.perception.grounding_dino import GroundingDINOOfficialTool, GroundingDINOTransformersTool
from specground.perception.rex_omni import RexOmniTool
from specground.perception.yolo_world import YOLOWorldOfficialTool, YOLOWorldTool
from specground.query.category_inference import infer_coco_categories, infer_coco_category
from specground.schemas.geometry import BoundingBox, iou


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def make_tool(args: argparse.Namespace, config: object) -> PerceptionTool:
    if args.detector_backend == "rex":
        return RexOmniTool(config.rex)
    if args.detector_backend == "groundingdino":
        return GroundingDINOTransformersTool(
            args.detector_model or "IDEA-Research/grounding-dino-tiny",
            device=args.device,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            max_det=args.max_det,
        )
    if args.detector_backend == "groundingdino_official":
        return GroundingDINOOfficialTool(
            args.detector_model or "weights/groundingdino_swint_ogc.pth",
            model_config_path=args.detector_config
            or "third_party/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            device=args.device,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            max_det=args.max_det,
        )
    if args.detector_backend == "yoloworld":
        return YOLOWorldTool(
            args.detector_model or "yolov8s-worldv2.pt",
            device=args.device,
            confidence=args.box_threshold,
            iou_threshold=args.iou_threshold,
            max_det=args.max_det,
        )
    if args.detector_backend == "yoloworld_official":
        return YOLOWorldOfficialTool(
            args.detector_model or "weights/yoloworld/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth",
            model_config_path=args.detector_config
            or (
                "third_party/YOLO-World/configs/pretrain/"
                "yolo_world_v2_s_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py"
            ),
            device=args.device,
            confidence=args.box_threshold,
            max_det=args.max_det,
        )
    raise ValueError(f"Unknown detector backend: {args.detector_backend}")


def is_fatal_cuda_error(exc: Exception) -> bool:
    message = str(exc).lower()
    fatal_fragments = (
        "illegal memory access",
        "device-side assert",
        "cuda error",
        "cublas_status",
        "cudnn_status",
    )
    return any(fragment in message for fragment in fatal_fragments)


def choose_prediction(
    proposals: list[PerceptionProposal],
    policy: str,
    *,
    largest_area_ratio: float = 1.1,
) -> BoundingBox | None:
    if not proposals:
        return None
    if policy == "first":
        return proposals[0].bbox
    if policy == "highest_score":
        return max(proposals, key=lambda proposal: proposal.score if proposal.score is not None else float("-inf")).bbox
    if policy == "largest_area":
        return max(proposals, key=lambda proposal: proposal.bbox.area).bbox
    if policy == "largest_area_ratio":
        first = proposals[0].bbox
        largest = max(proposals, key=lambda proposal: proposal.bbox.area).bbox
        return largest if largest.area >= first.area * largest_area_ratio else first
    raise ValueError(f"Unknown prediction policy: {policy}")


def phrases_for(sample_query: str, sample_category: str | None, phrase_mode: str) -> list[str]:
    category = (sample_category or "").strip()
    if phrase_mode == "direct_query":
        return [sample_query]
    if phrase_mode == "lexical_category":
        inferred = infer_coco_category(sample_query)
        return [inferred] if inferred else []
    if phrase_mode == "lexical_categories":
        return infer_coco_categories(sample_query, max_categories=6)
    if phrase_mode == "query_and_lexical_categories":
        return list(dict.fromkeys([sample_query, *infer_coco_categories(sample_query, max_categories=6)]))
    if phrase_mode == "oracle_category":
        return [category] if category else [sample_query]
    if phrase_mode == "query_and_oracle_category":
        return list(dict.fromkeys([phrase for phrase in (sample_query, category) if phrase]))
    raise ValueError(f"Unknown phrase mode: {phrase_mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="refcoco")
    parser.add_argument("--split-by", default="unc")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-seconds", type=float)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--detector-backend",
        choices=["rex", "groundingdino", "groundingdino_official", "yoloworld", "yoloworld_official"],
        required=True,
    )
    parser.add_argument("--detector-model")
    parser.add_argument("--detector-config")
    parser.add_argument("--device")
    parser.add_argument("--box-threshold", type=float, default=0.05)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--iou-threshold", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument(
        "--phrase-mode",
        choices=[
            "direct_query",
            "lexical_category",
            "lexical_categories",
            "query_and_lexical_categories",
            "oracle_category",
            "query_and_oracle_category",
        ],
        default="direct_query",
    )
    parser.add_argument(
        "--prediction-policy",
        choices=["first", "highest_score", "largest_area", "largest_area_ratio"],
        default="highest_score",
    )
    parser.add_argument("--largest-area-ratio", type=float, default=1.1)
    parser.add_argument("--abort-on-fatal-cuda", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")

    config = load_config(args.config)
    config.refcoco.dataset = args.dataset
    config.refcoco.split_by = args.split_by
    config.refcoco.split = args.split
    config.refcoco.max_samples = args.max_samples

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    completed_path = output_dir / "completed_ids.txt"
    latency_path = output_dir / "latency.csv"

    save_resolved_config(config, output_dir / "config.resolved.yaml")
    write_json(
        output_dir / "model_manifest.json",
        {
            "baseline": f"{args.detector_backend}_{args.phrase_mode}",
            "detector_backend": args.detector_backend,
            "detector_model": args.detector_model,
            "detector_config": args.detector_config,
            "uses_official_github_impl": args.detector_backend.endswith("_official"),
            "phrase_mode": args.phrase_mode,
            "uses_eval_category_for_phrases": args.phrase_mode in {"oracle_category", "query_and_oracle_category"},
            "box_threshold": args.box_threshold,
            "text_threshold": args.text_threshold,
            "iou_threshold": args.iou_threshold,
            "max_det": args.max_det,
            "prediction_policy": args.prediction_policy,
            "largest_area_ratio": args.largest_area_ratio,
            "git_commit": git_commit(),
        },
    )

    dataset = RefCOCODataset(
        config.paths.refcoco_root,
        dataset=args.dataset,
        split_by=args.split_by,
        split=args.split,
        coco_images_root=config.paths.coco_images_root or config.paths.refcoco_root,
        max_samples=args.max_samples,
    )
    write_json(
        output_dir / "environment.json",
        {
            "dataset_len": len(dataset),
            "config": config.model_dump(mode="json"),
            "python": shutil.which("python"),
        },
    )
    shard_sample_count = sum(1 for index in range(len(dataset)) if index % args.num_shards == args.shard_index)
    print(f"Dataset: {args.dataset}/{args.split_by}/{args.split}, samples={len(dataset)}")
    if args.num_shards > 1:
        print(f"Shard: {args.shard_index}/{args.num_shards}, shard_samples={shard_sample_count}")
    print(f"Output: {output_dir}")
    print(f"Detector: {args.detector_backend} {args.detector_model or ''}".strip())
    print(f"Phrase mode: {args.phrase_mode}")
    print(f"Prediction policy: {args.prediction_policy}")

    tool = make_tool(args, config)
    completed = load_completed_ids(completed_path) if args.resume else set()
    if not args.resume:
        predictions_path.write_text("", encoding="utf-8")
        completed_path.write_text("", encoding="utf-8")
        latency_path.write_text("", encoding="utf-8")

    started_all = time.monotonic()
    with predictions_path.open("a", encoding="utf-8") as pred_file, completed_path.open(
        "a", encoding="utf-8"
    ) as done_file, latency_path.open("a", encoding="utf-8", newline="") as latency_file:
        latency_writer = csv.DictWriter(
            latency_file,
            fieldnames=[
                "sample_id",
                "latency_seconds",
                "qwen_calls",
                "rex_calls",
                "detector_calls",
                "steps",
                "termination_reason",
            ],
        )
        if latency_path.stat().st_size == 0:
            latency_writer.writeheader()
        for index, sample in enumerate(dataset.iter_samples()):
            if index % args.num_shards != args.shard_index:
                continue
            if sample.sample_id in completed:
                continue
            if args.limit_seconds is not None and time.monotonic() - started_all > args.limit_seconds:
                print(f"Stopping because --limit-seconds={args.limit_seconds} was reached.")
                break

            sample_started = time.monotonic()
            proposals: list[PerceptionProposal] = []
            warnings: list[str] = []
            phrases = phrases_for(sample.query, sample.category, args.phrase_mode)
            termination_reason = f"{args.detector_backend}_{args.phrase_mode}"
            try:
                image = Image.open(sample.image_path).convert("RGB")
                if phrases:
                    result = tool.detect(
                        image,
                        phrases,
                        call_context={
                            "baseline": f"{args.detector_backend}_{args.phrase_mode}",
                            "phrase_mode": args.phrase_mode,
                        },
                    )
                    proposals = result.proposals
                else:
                    termination_reason = "no_inferred_category"
            except Exception as exc:
                if args.abort_on_fatal_cuda and is_fatal_cuda_error(exc):
                    print(
                        f"Fatal detector CUDA error at sample_index={index} "
                        f"sample_id={sample.sample_id}: {exc}",
                        flush=True,
                    )
                    raise
                termination_reason = f"{args.detector_backend}_error"
                warnings.append(str(exc))
            latency_seconds = time.monotonic() - sample_started

            pred_bbox = choose_prediction(
                proposals,
                args.prediction_policy,
                largest_area_ratio=args.largest_area_ratio,
            )
            proposal_boxes = [proposal.bbox for proposal in proposals]
            pred_iou = iou(pred_bbox, sample.gt_bbox) if pred_bbox else 0.0
            max_proposal_iou = max((iou(box, sample.gt_bbox) for box in proposal_boxes), default=0.0)
            failure_type = None
            if pred_bbox is None:
                failure_type = "DETECTOR_EMPTY"
            elif pred_iou < 0.5 and max_proposal_iou < 0.5:
                failure_type = "PROPOSAL_MISS"
            elif pred_iou < 0.5:
                failure_type = "SELECTION_ERROR"

            detector_calls = 1 if phrases else 0
            row = {
                "sample_index": index,
                "sample_id": sample.sample_id,
                "image_id": sample.image_id,
                "image_path": sample.image_path,
                "query": sample.query,
                "pred_bbox": pred_bbox.to_xyxy() if pred_bbox else None,
                "gt_bbox": sample.gt_bbox.to_xyxy(),
                "category": sample.category,
                "iou": pred_iou,
                "correct_05": pred_iou >= 0.5,
                "max_proposal_iou": max_proposal_iou,
                "proposal_recall_05": max_proposal_iou >= 0.5,
                "proposal_boxes": [box.to_xyxy() for box in proposal_boxes],
                "proposal_count": len(proposal_boxes),
                "phrases": phrases,
                "proposal_phrases": [proposal.phrase for proposal in proposals],
                "qwen_calls": 0,
                "rex_calls": 1 if args.detector_backend == "rex" else 0,
                "detector_calls": detector_calls,
                "steps": 1,
                "termination_reason": termination_reason,
                "failure_type": failure_type,
                "trace_path": None,
                "latency_seconds": latency_seconds,
                "warnings": warnings,
                "baseline": f"{args.detector_backend}_{args.phrase_mode}",
                "detector_backend": args.detector_backend,
                "detector_model": args.detector_model,
                "prediction_policy": args.prediction_policy,
                "largest_area_ratio": args.largest_area_ratio,
                "proposal_scores": [proposal.score for proposal in proposals],
                "proposal_labels": [proposal.raw_label for proposal in proposals],
            }
            pred_file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            pred_file.flush()
            done_file.write(sample.sample_id + "\n")
            done_file.flush()
            latency_writer.writerow(
                {
                    "sample_id": sample.sample_id,
                    "latency_seconds": latency_seconds,
                    "qwen_calls": 0,
                    "rex_calls": row["rex_calls"],
                    "detector_calls": detector_calls,
                    "steps": 1,
                    "termination_reason": termination_reason,
                }
            )
            latency_file.flush()
            print(
                f"[{index + 1}/{len(dataset)}] {sample.sample_id} "
                f"IoU={pred_iou:.3f} propIoU={max_proposal_iou:.3f} "
                f"props={len(proposal_boxes)} term={termination_reason} lat={latency_seconds:.1f}s"
            )

    rows = load_prediction_rows(predictions_path)
    metrics = summarize(rows)
    detector_calls = [int(row.get("detector_calls", 0) or 0) for row in rows]
    if detector_calls:
        metrics["avg_detector_calls"] = sum(detector_calls) / len(detector_calls)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "failure_summary.json", metrics.get("failure_counts", {}))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
