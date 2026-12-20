#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPEC_PYTHON="${SPEC_PYTHON:-python3}"
DETECTOR_PYTHON="${DETECTOR_PYTHON:-$SPEC_PYTHON}"
CONFIG="${CONFIG:-$ROOT_DIR/configs/default.yaml}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8002}"
OPENAI_MODEL="${OPENAI_MODEL:-qwen3.6-35b}"
RUN_BASELINES="${RUN_BASELINES:-1}"
RUN_SPECGROUND="${RUN_SPECGROUND:-1}"
BRANCH="${BRANCH:-${1:-groundingdino_t}}"

SPLITS=(
  "refcoco|unc|val"
  "refcoco|unc|testA"
  "refcoco|unc|testB"
  "refcoco+|unc|val"
  "refcoco+|unc|testA"
  "refcoco+|unc|testB"
  "refcocog|umd|val"
  "refcocog|umd|test"
)

tag_for() {
  printf '%s_%s_%s' "${1//+/plus}" "$2" "$3"
}

case "$BRANCH" in
  groundingdino_t|groundingdino|groundingdino_official)
    RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/outputs/runs/refcoco_groundingdino_t}"
    DETECTOR_BACKEND="${DETECTOR_BACKEND:-groundingdino_official}"
    DETECTOR_LABEL="${DETECTOR_LABEL:-groundingdino_t}"
    DETECTOR_MODEL="${DETECTOR_MODEL:-weights/groundingdino_swint_ogc.pth}"
    DETECTOR_CONFIG="${DETECTOR_CONFIG:-third_party/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py}"
    DETECTOR_DEVICE="${DETECTOR_DEVICE:-cuda:0}"
    BOX_THRESHOLD="${BOX_THRESHOLD:-0.25}"
    TEXT_THRESHOLD="${TEXT_THRESHOLD:-0.20}"
    IOU_THRESHOLD="${IOU_THRESHOLD:-0.70}"
    ;;
  yoloworld_v2s|yoloworld|yoloworld_official)
    RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/outputs/runs/refcoco_yoloworld_v2s}"
    DETECTOR_BACKEND="${DETECTOR_BACKEND:-yoloworld_official}"
    DETECTOR_LABEL="${DETECTOR_LABEL:-yoloworld_v2s}"
    DETECTOR_MODEL="${DETECTOR_MODEL:-weights/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth}"
    DETECTOR_CONFIG="${DETECTOR_CONFIG:-third_party/YOLO-World/configs/pretrain/yolo_world_v2_s_vlpan_bn_2e-3_100e_4x8gpus_obj365v1_goldg_train_lvis_minival.py}"
    DETECTOR_DEVICE="${DETECTOR_DEVICE:-cuda:0}"
    BOX_THRESHOLD="${BOX_THRESHOLD:-0.05}"
    TEXT_THRESHOLD="${TEXT_THRESHOLD:-0.20}"
    IOU_THRESHOLD="${IOU_THRESHOLD:-0.70}"
    ;;
  *)
    echo "Unknown BRANCH=$BRANCH" >&2
    exit 1
    ;;
esac

MAX_DET="${MAX_DET:-100}"
mkdir -p "$RUN_ROOT"

detector_config_args() {
  if [[ "$DETECTOR_BACKEND" == *_official && -n "${DETECTOR_CONFIG:-}" ]]; then
    printf '%s\n' --detector-config "$DETECTOR_CONFIG"
  fi
}

run_detector_stage() {
  local phrase_mode="$1"
  local output_dir="$2"
  local log_path="$3"
  local dataset="$4"
  local split_by="$5"
  local split="$6"

  if [[ -s "$output_dir/metrics.json" && -s "$output_dir/predictions.jsonl" ]]; then
    return 0
  fi

  "$DETECTOR_PYTHON" "$ROOT_DIR/scripts/evaluate_refcoco_detector_baseline.py" \
    --config "$CONFIG" \
    --dataset "$dataset" \
    --split-by "$split_by" \
    --split "$split" \
    --output-dir "$output_dir" \
    --detector-backend "$DETECTOR_BACKEND" \
    --detector-model "$DETECTOR_MODEL" \
    $(detector_config_args) \
    --device "$DETECTOR_DEVICE" \
    --phrase-mode "$phrase_mode" \
    --box-threshold "$BOX_THRESHOLD" \
    --text-threshold "$TEXT_THRESHOLD" \
    --iou-threshold "$IOU_THRESHOLD" \
    --max-det "$MAX_DET" \
    --prediction-policy highest_score \
    --abort-on-fatal-cuda \
    --resume \
    > "$log_path" 2>&1
}

if [[ "$RUN_BASELINES" == "1" ]]; then
  for split_spec in "${SPLITS[@]}"; do
    IFS='|' read -r dataset split_by split <<< "$split_spec"
    tag="$(tag_for "$dataset" "$split_by" "$split")"
    split_root="$RUN_ROOT/$tag"
    log_dir="$split_root/logs"
    mkdir -p "$log_dir"
    run_detector_stage direct_query "$split_root/detector_direct" "$log_dir/detector_direct.log" "$dataset" "$split_by" "$split"
    run_detector_stage lexical_categories "$split_root/detector_lexical_categories" "$log_dir/detector_lexical_categories.log" "$dataset" "$split_by" "$split"
  done
fi

if [[ "$RUN_SPECGROUND" == "1" ]]; then
  for split_spec in "${SPLITS[@]}"; do
    IFS='|' read -r dataset split_by split <<< "$split_spec"
    tag="$(tag_for "$dataset" "$split_by" "$split")"
    split_root="$RUN_ROOT/$tag"
    log_dir="$split_root/logs"
    direct_dir="$split_root/detector_direct"
    lex_dir="$split_root/detector_lexical_categories"
    spec_dir="$split_root/specground"
    mkdir -p "$log_dir"

    "$SPEC_PYTHON" "$ROOT_DIR/scripts/specground_qwen_candidate_verifier.py" \
      --config "$CONFIG" \
      --anchor-predictions "$direct_dir/predictions.jsonl" \
      --expansion-predictions "$lex_dir/predictions.jsonl" \
      --output-dir "$spec_dir" \
      --selection fair_broad \
      --selection-order risk_operator_desc \
      --risk-profile multi_priority \
      --risk-threshold 1.2 \
      --max-candidates 8 \
      --anchor-guard conservative \
      --min-switch-confidence 0.68 \
      --pairwise-check off \
      --ablation full \
      --prompt-context risk_operator \
      --max-graph-edges 24 \
      --operator-override-margin 0.6 \
      --operator-source-prior 0.35 \
      --operator-gate prior \
      --resume \
      --resume-extend-verifier-limit \
      --verifier-backend openai \
      --openai-base-url "$OPENAI_BASE_URL" \
      --openai-model "$OPENAI_MODEL" \
      --openai-api-key EMPTY \
      --openai-response-format json_schema \
      --max-verifier-tokens 512 \
      --verifier-reasoning-field \
      --temperature 0 \
      --top-p 0.8 \
      --seed 7 \
      --max-retries 4 \
      --verifier-votes 1 \
      --vote-temperature 0 \
      --candidate-image-max-side 900 \
      --candidate-crop-cell 172 \
      > "$log_dir/specground.log" 2>&1

    "$SPEC_PYTHON" "$ROOT_DIR/scripts/compare_specground_to_baseline.py" \
      --baseline-predictions "$direct_dir/predictions.jsonl" \
      --specground-predictions "$spec_dir/predictions.jsonl" \
      --output-dir "$spec_dir/comparison" \
      --dataset-tag "$tag" \
      --detector-label "$DETECTOR_LABEL" \
      > "$log_dir/comparison.log" 2>&1
  done
fi
