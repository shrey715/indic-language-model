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

# run_step_bg / wait_steps: Hindi and Nepali are two fully independent models
# (own weights, own checkpoints -- constraint 1) evaluated against two
# separate GPUs, so every --post-training step below launches both languages
# concurrently (CUDA_VISIBLE_DEVICES 0 vs 1) instead of the sequential
# run_step calls used elsewhere in this file, then waits for the pair before
# moving on to whatever step (e.g. reasoning_comparison) needs both done.
#
# run_step_bg sets $LAST_BG_PID rather than returning the pid via `echo` +
# `$(...)` capture -- command substitution always forks a subshell, so a
# background job started *inside* one is a child of that (already-exited)
# subshell, not of this script; a later `wait "$pid"` on it fails with
# "not a child of this shell" even though the job is running fine. Setting a
# global from a directly-called function (no subshell) keeps the job a real
# child of this script's own process, which `wait` can track.
run_step_bg() {
    local name="$1" cvd="$2"
    shift 2
    local log_file="$LOG_DIR/${name}.log"
    echo "=== [$(date -u +%FT%TZ)] Starting (bg, GPU $cvd): $name ===" >&2
    CUDA_VISIBLE_DEVICES="$cvd" "$@" > "$log_file" 2>&1 &
    LAST_BG_PID=$!
}

wait_steps() {
    # Usage: wait_steps "name1:pid1" "name2:pid2" ...
    local failed=0 entry name pid
    for entry in "$@"; do
        name="${entry%%:*}"
        pid="${entry##*:}"
        if wait "$pid"; then
            echo "=== [$(date -u +%FT%TZ)] Done: $name ==="
        else
            echo "=== [$(date -u +%FT%TZ)] FAILED: $name -- see $LOG_DIR/${name}.log ===" >&2
            failed=1
        fi
    done
    if [[ $failed -ne 0 ]]; then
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
    run_step_bg "22_reasoning_eval_hindi" 0 uv run hindi/eval/run_reasoning_eval.py --device cuda:0; p1=$LAST_BG_PID
    run_step_bg "23_reasoning_eval_nepali" 1 uv run nepali/eval/run_reasoning_eval.py --device cuda:0; p2=$LAST_BG_PID
    wait_steps "22_reasoning_eval_hindi:$p1" "23_reasoning_eval_nepali:$p2"

    run_step "24_reasoning_comparison" uv run scripts/eval/reasoning_comparison.py

    run_step_bg "25_attention_analysis_hindi_pretrained" 0 uv run hindi/eval/run_attention_analysis.py --checkpoint hindi/train/checkpoints/latest.pt --report-dir report/phase3/figures --tag pretrained --device cuda:0; p1=$LAST_BG_PID
    run_step_bg "27_attention_analysis_nepali_pretrained" 1 uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints/latest.pt --report-dir report/phase3/figures --tag pretrained --device cuda:0; p2=$LAST_BG_PID
    wait_steps "25_attention_analysis_hindi_pretrained:$p1" "27_attention_analysis_nepali_pretrained:$p2"

    run_step_bg "26_attention_analysis_hindi_finetuned" 0 uv run hindi/eval/run_attention_analysis.py --checkpoint hindi/train/checkpoints_finetune/latest.pt --report-dir report/phase3/figures --tag finetuned --device cuda:0; p1=$LAST_BG_PID
    run_step_bg "28_attention_analysis_nepali_finetuned" 1 uv run nepali/eval/run_attention_analysis.py --checkpoint nepali/train/checkpoints_finetune/latest.pt --report-dir report/phase3/figures --tag finetuned --device cuda:0; p2=$LAST_BG_PID
    wait_steps "26_attention_analysis_hindi_finetuned:$p1" "28_attention_analysis_nepali_finetuned:$p2"

    run_step_bg "29_reasoning_attention_hindi_pretrained" 0 uv run hindi/eval/run_reasoning_attention_example.py --checkpoint hindi/train/checkpoints/latest.pt --tag pretrained --device cuda:0; p1=$LAST_BG_PID
    run_step_bg "31_reasoning_attention_nepali_pretrained" 1 uv run nepali/eval/run_reasoning_attention_example.py --checkpoint nepali/train/checkpoints/latest.pt --tag pretrained --device cuda:0; p2=$LAST_BG_PID
    wait_steps "29_reasoning_attention_hindi_pretrained:$p1" "31_reasoning_attention_nepali_pretrained:$p2"

    run_step_bg "30_reasoning_attention_hindi_finetuned" 0 uv run hindi/eval/run_reasoning_attention_example.py --checkpoint hindi/train/checkpoints_finetune/latest.pt --tag finetuned --device cuda:0; p1=$LAST_BG_PID
    run_step_bg "32_reasoning_attention_nepali_finetuned" 1 uv run nepali/eval/run_reasoning_attention_example.py --checkpoint nepali/train/checkpoints_finetune/latest.pt --tag finetuned --device cuda:0; p2=$LAST_BG_PID
    wait_steps "30_reasoning_attention_hindi_finetuned:$p1" "32_reasoning_attention_nepali_finetuned:$p2"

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
