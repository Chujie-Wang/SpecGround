#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-$ROOT_DIR/configs/default.yaml}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/outputs/runs/refcoco_rex}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8002}"
OPENAI_MODEL="${OPENAI_MODEL:-qwen3.6-35b}"

mkdir -p "$RUN_ROOT"

run_split() {
  local dataset="$1"
  local split_by="$2"
  local split="$3"
  local tag="${dataset//+/plus}_${split_by}_${split}"
  local split_root="$RUN_ROOT/$tag"
  local rex_dir="$split_root/rex_direct"
  local lex_dir="$split_root/rex_lexical_categories"
  local spec_dir="$split_root/specground"
  local log_dir="$split_root/logs"
  mkdir -p "$log_dir"

  if [[ ! -s "$rex_dir/metrics.json" ]]; then
    "$PYTHON" "$ROOT_DIR/scripts/evaluate_refcoco_rex_baseline.py" \
      --config "$CONFIG" \
      --dataset "$dataset" \
      --split-by "$split_by" \
      --split "$split" \
      --output-dir "$rex_dir" \
      --prediction-policy first \
      --resume \
      > "$log_dir/rex_direct.log" 2>&1
  fi

  if [[ ! -s "$lex_dir/metrics.json" ]]; then
    "$PYTHON" "$ROOT_DIR/scripts/evaluate_rex_recovery_upper_bound.py" \
      --config "$CONFIG" \
      --dataset "$dataset" \
      --split-by "$split_by" \
      --split "$split" \
      --baseline-predictions "$rex_dir/predictions.jsonl" \
      --output-dir "$lex_dir" \
      --selection all \
      --phrase-mode lexical_categories \
      --resume \
      --quiet \
      > "$log_dir/rex_lexical_categories.log" 2>&1
  fi

  "$PYTHON" "$ROOT_DIR/scripts/specground_qwen_candidate_verifier.py" \
    --config "$CONFIG" \
    --anchor-predictions "$rex_dir/predictions.jsonl" \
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

  "$PYTHON" "$ROOT_DIR/scripts/compare_specground_to_baseline.py" \
    --baseline-predictions "$rex_dir/predictions.jsonl" \
    --specground-predictions "$spec_dir/predictions.jsonl" \
    --output-dir "$spec_dir/comparison" \
    --dataset-tag "$tag" \
    --detector-label rex_omni \
    > "$log_dir/comparison.log" 2>&1
}

run_split refcoco unc val
run_split refcoco unc testA
run_split refcoco unc testB
run_split refcoco+ unc val
run_split refcoco+ unc testA
run_split refcoco+ unc testB
run_split refcocog umd val
run_split refcocog umd test
