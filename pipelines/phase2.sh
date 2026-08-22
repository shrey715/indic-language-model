#!/usr/bin/env bash
#
# phase2.sh (pipelines)
#
# Purpose: Orchestrates Phase 2 (architecture + tests + binarization +
# smoke test + evaluation + attention analysis + figures), mirroring
# phase1.sh's run_step tee-to-log pattern. Split into three modes because
# full pretraining takes hours -- it is a deliberate, explicit action, never
# something this script triggers on its own:
#
#   pipelines/phase2.sh                  default: env check, unit tests,
#                                         binarization, 50-step smoke tests
#                                         on both GPUs. Exits printing the
#                                         exact commands to launch full
#                                         training -- does NOT launch them.
#   pipelines/phase2.sh --launch-training [EPOCHS]   starts both full
#                                         pretraining runs detached (nohup),
#                                         2 GPUs/language via DistributedData-
#                                         Parallel (torchrun) -- Hindi on
#                                         physical GPUs 0,1, Nepali on 2,3.
#                                         EPOCHS (default 1) is the target
#                                         number of full passes over each
#                                         language's own corpus. Run this by
#                                         hand, only when ready to commit
#                                         multi-hour GPU time on 4 GPUs.
#   pipelines/phase2.sh --post-training      run once both trainings are
#                                         confirmed done: evaluation,
#                                         attention analysis, resource
#                                         comparison, figures, status summary.
#
# Usage:
#   pipelines/phase2.sh
#   pipelines/phase2.sh --launch-training
#   pipelines/phase2.sh --launch-training 4
#   pipelines/phase2.sh --post-training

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
    EPOCHS="${2:-1}"
    echo "Launching full pretraining runs, detached (nohup), 2 GPUs/language via DDP (torchrun), $EPOCHS epoch(s)."
    CUDA_VISIBLE_DEVICES=0,1 nohup uv run torchrun --standalone --nproc_per_node=2 \
        hindi/train/pretrain.py --epochs "$EPOCHS" \
        > "$LOG_DIR/06_pretrain_hindi.log" 2>&1 &
    disown
    CUDA_VISIBLE_DEVICES=2,3 nohup uv run torchrun --standalone --nproc_per_node=2 \
        nepali/train/pretrain.py --epochs "$EPOCHS" \
        > "$LOG_DIR/07_pretrain_nepali.log" 2>&1 &
    disown
    echo "Launched. Monitor with:"
    echo "  tail -f $LOG_DIR/06_pretrain_hindi.log $LOG_DIR/07_pretrain_nepali.log"
    echo "Resume an interrupted run with: CUDA_VISIBLE_DEVICES=<0,1|2,3> uv run torchrun --standalone --nproc_per_node=2 <lang>/train/pretrain.py --epochs $EPOCHS --resume-from <lang>/train/checkpoints/latest.pt"
    exit 0
fi

if [[ "$MODE" == "--post-training" ]]; then
    run_step "08_eval_hindi" uv run hindi/eval/run_eval.py
    run_step "09_eval_nepali" uv run nepali/eval/run_eval.py
    run_step "10_attention_analysis_hindi" uv run hindi/eval/run_attention_analysis.py
    run_step "11_attention_analysis_nepali" uv run nepali/eval/run_attention_analysis.py
    run_step "12_resource_comparison" uv run scripts/eval/resource_comparison.py
    run_step "13_figures" uv run scripts/processing/phase2_figs.py
    run_step "14_example_attention_hindi" uv run hindi/eval/run_example_attention.py
    run_step "15_example_attention_nepali" uv run nepali/eval/run_example_attention.py

    STATUS_LOG="$LOG_DIR/00_status_summary.log"
    {
        echo "Phase 2 status -- $(date -u +%FT%TZ)"
        echo
        grep -E "^\[HINDI\]|^\[NEPALI\]" "$LOG_DIR/08_eval_hindi.log" "$LOG_DIR/09_eval_nepali.log"
    } > "$STATUS_LOG"

    echo
    echo "=== Phase 2 post-training pipeline complete ==="
    cat "$STATUS_LOG"
    echo
    echo "Logs: $LOG_DIR"
    echo "Figures: $REPO_ROOT/report/phase2/figures"
    exit 0
fi

# --- default mode: everything short of committing GPU-hours ---

run_step "00_verify_environment" \
    uv run python -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() >= 2; print('torch', torch.__version__, 'devices', torch.cuda.device_count())"

run_step "01_unit_tests" \
    uv run pytest scripts/model scripts/train scripts/eval scripts/common -v

run_step "02_binarize_hindi" \
    uv run hindi/train/binarize.py

run_step "03_binarize_nepali" \
    uv run nepali/train/binarize.py

run_step "04_smoke_test_pretrain_hindi" \
    uv run hindi/train/pretrain.py --device cuda:0 --max-steps 50 --no-wandb

run_step "05_smoke_test_pretrain_nepali" \
    uv run nepali/train/pretrain.py --device cuda:1 --max-steps 50 --no-wandb

echo
echo "=== Phase 2 default pipeline complete ==="
echo "Everything short of full pretraining is verified working."
echo "To launch the full multi-hour training runs, run:"
echo "  pipelines/phase2.sh --launch-training"
echo "Once both are done, run:"
echo "  pipelines/phase2.sh --post-training"
