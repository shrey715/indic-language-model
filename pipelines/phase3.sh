#!/usr/bin/env bash
#
# phase3.sh (pipelines)
#
# Purpose: Orchestrates Phase 3 (synthetic reasoning dataset generation +
# leakage audit + unit tests + finetuning smoke test + finetuning +
# reasoning eval + attention comparison), mirroring phase2.sh's run_step
# tee-to-log pattern exactly. Split into three modes for the same reason as
# phase2.sh -- finetuning is comparatively cheap (minutes, not hours; see
# report/phase3/report.tex's measured wall-clock), but is still never
# launched automatically:
#
#   pipelines/phase3.sh                  default: env check, unit tests,
#                                         reasoning-dataset generation (both
#                                         languages), leakage audit (hard
#                                         gate -- fails the pipeline if
#                                         violated), 1-epoch finetuning
#                                         smoke tests. Exits printing the
#                                         exact commands to launch full
#                                         finetuning -- does NOT launch them.
#   pipelines/phase3.sh --launch-training [EPOCHS]   starts both full
#                                         finetuning runs detached (nohup),
#                                         one GPU per language (no DDP --
#                                         the finetuning corpus is small
#                                         enough that this is not compute-
#                                         bound across multiple GPUs).
#                                         EPOCHS overrides config.yaml's
#                                         finetune.epochs for both languages
#                                         if given. Run this by hand.
#   pipelines/phase3.sh --post-training      run once both finetuning runs
#                                         are confirmed done: reasoning eval
#                                         (pretrained vs finetuned, both
#                                         languages), cross-language
#                                         comparison, attention analysis +
#                                         reasoning-attention-example
#                                         (pretrained vs finetuned, both
#                                         languages), status summary.
#
# Usage:
#   pipelines/phase3.sh
#   pipelines/phase3.sh --launch-training
#   pipelines/phase3.sh --launch-training 5
#   pipelines/phase3.sh --post-training

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_ROOT/pipelines/logs"
mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"

MODE="${1:-default}"

run_step() {
    local name="$1"
    shift
    local log_file="$LOG_DIR/${name}.log"
    echo "=== [$(date -u +%FT%TZ)] Starting: $name ==="
    if "$@" > >(tee "$log_file") 2> >(tee -a "$log_file" >&2); then
        echo "=== [$(date -u +%FT%TZ)] Done: $name ==="
    else
        echo "=== [$(date -u +%FT%TZ)] FAILED: $name -- see $log_file ===" >&2
        exit 1
    fi
}

if [[ "$MODE" == "--launch-training" ]]; then
    EPOCHS_ARG=()
    if [[ -n "${2:-}" ]]; then
        EPOCHS_ARG=(--epochs "$2")
    fi
    echo "Launching full reasoning-finetuning runs, detached (nohup), one GPU per language, ${2:-config.yaml default} epoch(s)."
    CUDA_VISIBLE_DEVICES=0 nohup uv run hindi/train/finetune.py --device cuda:0 "${EPOCHS_ARG[@]}" \
        > "$LOG_DIR/20_finetune_hindi.log" 2>&1 &
    disown
    CUDA_VISIBLE_DEVICES=1 nohup uv run nepali/train/finetune.py --device cuda:0 "${EPOCHS_ARG[@]}" \
        > "$LOG_DIR/21_finetune_nepali.log" 2>&1 &
    disown
    echo "Launched. Monitor with:"
    echo "  tail -f $LOG_DIR/20_finetune_hindi.log $LOG_DIR/21_finetune_nepali.log"
    echo "Resume an interrupted run with: uv run <lang>/train/finetune.py --device cuda:0 --resume-from <lang>/train/checkpoints_finetune/latest.pt"
    exit 0
fi

if [[ "$MODE" == "--post-training" ]]; then
    run_step "22_reasoning_eval_hindi" uv run hindi/eval/run_reasoning_eval.py
    run_step "23_reasoning_eval_nepali" uv run nepali/eval/run_reasoning_eval.py
    run_step "24_reasoning_comparison" uv run scripts/eval/reasoning_comparison.py

    run_step "25_attention_analysis_hindi_pretrained" uv run hindi/eval/run_attention_analysis.py --checkpoint hindi/train/checkpoints/latest.pt --report-dir report/phase3/figures --tag pretrained
    run_step "26_attention_analysis_hindi_finetuned" uv run hindi/eval/run_attention_analysis.py --checkpoint hindi/train/checkpoints_finetune/latest.pt --report-dir report/phase3/figures --tag finetuned
    run_step "27_attention_analysis_nepali_pretrained" uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints/latest.pt --report-dir report/phase3/figures --tag pretrained
    run_step "28_attention_analysis_nepali_finetuned" uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints_finetune/latest.pt --report-dir report/phase3/figures --tag finetuned

    run_step "29_reasoning_attention_hindi_pretrained" uv run hindi/eval/run_reasoning_attention_example.py --checkpoint hindi/train/checkpoints/latest.pt --tag pretrained
    run_step "30_reasoning_attention_hindi_finetuned" uv run hindi/eval/run_reasoning_attention_example.py --checkpoint hindi/train/checkpoints_finetune/latest.pt --tag finetuned
    run_step "31_reasoning_attention_nepali_pretrained" uv run nepali/eval/run_reasoning_attention_example.py --checkpoint nepali/train/checkpoints/latest.pt --tag pretrained
    run_step "32_reasoning_attention_nepali_finetuned" uv run nepali/eval/run_reasoning_attention_example.py --checkpoint nepali/train/checkpoints_finetune/latest.pt --tag finetuned

    STATUS_LOG="$LOG_DIR/00_status_summary_phase3.log"
    {
        echo "Phase 3 status -- $(date -u +%FT%TZ)"
        echo
        grep -E "^\[HINDI\]|^\[NEPALI\]" "$LOG_DIR/22_reasoning_eval_hindi.log" "$LOG_DIR/23_reasoning_eval_nepali.log"
    } > "$STATUS_LOG"

    echo
    echo "=== Phase 3 post-training pipeline complete ==="
    cat "$STATUS_LOG"
    echo
    echo "Logs: $LOG_DIR"
    echo "Figures: $REPO_ROOT/report/phase3/figures"
    exit 0
fi

# --- default mode: everything short of committing GPU-hours ---

run_step "00_verify_environment" \
    uv run python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'devices', torch.cuda.device_count())"

run_step "01_unit_tests" \
    uv run pytest scripts/model scripts/train scripts/eval scripts/common scripts/processing/synthetic -v

run_step "02_generate_reasoning_hindi" \
    uv run hindi/reasoning/generate.py

run_step "03_generate_reasoning_nepali" \
    uv run nepali/reasoning/generate.py

run_step "04_leakage_audit_hindi" \
    uv run scripts/processing/synthetic/check_no_leakage.py --lang hindi

run_step "05_leakage_audit_nepali" \
    uv run scripts/processing/synthetic/check_no_leakage.py --lang nepali

run_step "06_smoke_test_finetune_hindi" \
    uv run hindi/train/finetune.py --device cuda:0 --epochs 1 --no-wandb

run_step "07_smoke_test_finetune_nepali" \
    uv run nepali/train/finetune.py --device cuda:0 --epochs 1 --no-wandb

echo
echo "=== Phase 3 default pipeline complete ==="
echo "Everything short of full finetuning is verified working, and the leakage audit passed."
echo "To launch the full finetuning runs, run:"
echo "  pipelines/phase3.sh --launch-training"
echo "Once both are done, run:"
echo "  pipelines/phase3.sh --post-training"
