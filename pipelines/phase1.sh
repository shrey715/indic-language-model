#!/usr/bin/env bash
#
# phase1.sh (pipelines)
#
# Purpose: Runs the Phase 1 pipeline end to end, from already-collected raw
# data through the tokenizer sweep, the exported perplexity filter, and
# report figures, logging every step to pipelines/logs/ -- source material
# for hand-writing report/phase1/report.tex, and a reproducibility record
# of exactly what a real run did. The tokenizer itself has no separate
# "finalize" step -- all six swept sizes are small enough to just commit
# directly (see scripts/processing/tokenizer/train.py); which one this
# project uses is a constant in scripts/processing/phase1_figs.py.
#
# Scope: starts from cleaning, not from data collection. Sangraha download
# and news scraping are both already complete, and re-running them would
# pull fresh data (today's news, a fresh Sangraha snapshot) instead of
# reproducing the already-verified corpus -- scrapers also stay off until
# explicitly resumed, by standing project rule. archive_org/collect.py is
# built and verified but was never run at scale and stays that way here too
# (see report/phase1/report.tex's Challenges section once written). If you
# actually need to re-collect, run those scripts individually first.
#
# --downloaded-kept-ratio 3.98 for Hindi below is reconstructed from this
# project's own session history (Hindi's manual share landed just under the
# 20% floor without a cap tuned this precisely; Nepali cleared the floor
# naturally and needs no cap) -- it is NOT read from any persisted log, since
# clean_and_split.py doesn't record this flag in pipeline_stats.json. Verify
# this is still what you want before relying on it to exactly reproduce the
# current committed corpus; the existing hindi/nepali/data/processed/ output
# is already correct and doesn't need a fresh run to be trusted.
#
# Usage:
#   pipelines/phase1.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_ROOT/pipelines/logs"
mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"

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

run_step "01_clean_and_split_hindi" \
    uv run scripts/processing/pipeline/clean_and_split.py --lang hindi --workers 16 --downloaded-kept-ratio 3.98

run_step "02_clean_and_split_nepali" \
    uv run scripts/processing/pipeline/clean_and_split.py --lang nepali --workers 16

run_step "03_corpus_stats" \
    uv run scripts/processing/stats/corpus_stats.py --lang hindi nepali

run_step "04_tokenizer_sweep" \
    uv run scripts/processing/sweep_tokenizer_vocab.py --lang hindi nepali

run_step "05_perplexity_export" \
    uv run scripts/processing/perplexity/export.py --lang hindi nepali

run_step "06_figures" \
    uv run scripts/processing/phase1_figs.py

# Pull the hard-requirement verdicts (500M-word target, 20% manual floor) out of
# step 03's log into their own file, so pass/fail status is visible without
# reading through the full run -- "keeping a tab" on both requirements.
STATUS_LOG="$LOG_DIR/00_status_summary.log"
{
    echo "Phase 1 status -- $(date -u +%FT%TZ)"
    echo
    grep -E "^\[HINDI\]|^\[NEPALI\]" "$LOG_DIR/03_corpus_stats.log"
} > "$STATUS_LOG"

echo
echo "=== Phase 1 pipeline complete ==="
cat "$STATUS_LOG"
echo
echo "Logs: $LOG_DIR"
echo "Figures/tables: $REPO_ROOT/report/phase1/figures"
