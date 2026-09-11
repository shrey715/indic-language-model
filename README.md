[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Q6gOCxoh)

# Indic Language Models

Two fully independent, from-scratch decoder-only Transformer language models -- Model H (Hindi, higher-resource) and Model L (Nepali, lower-resource) -- built across three phases: data pipeline + tokenizer (Phase 1), pretraining + evaluation (Phase 2), reasoning finetuning + attention analysis (Phase 3). No shared data, vocabulary, or weights between the two languages at any point; no pretrained models, no pretrained tokenizers, no HuggingFace `transformers` classes anywhere -- positional embeddings, multi-head attention, and causal masking are all student-implemented (`scripts/model/transformer.py`).

## Structure

Each of `hindi/` and `nepali/` mirrors the same layout:

```
<lang>/
├── configs/               # config.py + config.yaml -- architecture, training, and finetuning hyperparameters
├── data/                  # raw + processed pretraining corpus (gitignored, symlink to ssd_scratch -- see Corpus below)
├── tokenizer/models/      # all 5 swept BPE vocab sizes, trained from scratch, committed directly
├── perplexity_filter/     # calibrated KenLM fluency filter used during cleaning (exported artifact only)
├── reasoning/              # Phase 3: generate.py + data/ (synthetic reasoning dataset, gitignored -- see below)
├── train/
│   ├── pretrain.py, binarize.py, finetune.py
│   ├── checkpoints{,_no_pos_emb,_finetune}/    # gitignored, symlinks to ssd_scratch
│   └── logs{,_no_pos_emb,_finetune}/           # run.log + metrics.jsonl -- committed, the real reproducible artifacts
└── eval/
    ├── run_eval.py, run_attention_analysis.py, run_example_attention.py       # Phase 2
    └── run_reasoning_eval.py, run_reasoning_attention_example.py              # Phase 3
```

Shared code lives in `scripts/`:
- `scripts/collection/` -- Sangraha download, Wikipedia extraction, news scraping, archive.org OCR collection (Phase 1).
- `scripts/processing/` -- cleaning, dedup, perplexity filtering, tokenizer training, corpus verification, report figures (Phase 1), plus `synthetic/` -- the Phase 3 synthetic reasoning-dataset generator (template families, per-language phrasebanks, leakage audit).
- `scripts/model/` -- the from-scratch decoder-only Transformer (`transformer.py`), shared unchanged across all three phases.
- `scripts/train/` -- the shared pretraining loop (`pretrain.py`, `dataset.py`) and reasoning-finetuning loop (`finetune.py`, `finetune_dataset.py`).
- `scripts/eval/` -- PPL/BPB (`eval_lm.py`), generation quality (`eval_generation.py`), attention analysis (`attention_metrics.py`), reasoning exact-match (`eval_reasoning.py`), and cross-language comparisons (`resource_comparison.py`, `reasoning_comparison.py`).
- `scripts/common/` -- shared utilities (repo-root resolution, checkpoint save/load).
- `scripts/publish/` -- pushes data (`push_to_hf.py`) and checkpoints (`push_checkpoints_to_hf.py`) to the public HF repo.

## Reproducing the pipeline

```
pipelines/phase1.sh
pipelines/phase2.sh [--launch-training [EPOCHS] | --post-training]
pipelines/phase3.sh [--launch-training [EPOCHS] | --post-training]
```

Each script's default mode runs everything short of committing real GPU time (environment checks, unit tests, data prep, smoke tests) and prints the exact command to launch the real run -- training/finetuning is never triggered automatically. `--launch-training` starts the actual multi-GPU pretraining (Phase 2, hours) or single-GPU reasoning finetuning (Phase 3, minutes) detached; `--post-training` runs evaluation, attention analysis, and figure generation once a run is confirmed done. Every step logs to `pipelines/logs/`, and `pipelines/logs/00_status_summary*.log` tracks the pipeline's own health checks after each run.

## Tokenizer

Both languages' BPE tokenizers (SentencePiece, trained from scratch on this project's own corpus -- no pretrained vocabulary) are committed directly in this repo, all 5 swept vocab sizes (4k-64k) for each language:

- [`hindi/tokenizer/models/`](hindi/tokenizer/models/)
- [`nepali/tokenizer/models/`](nepali/tokenizer/models/)

There's no separate "finalize" step picking one file out -- the size this project actually uses (8,192 for both languages, `VOCAB_SIZE` in `<lang>/configs/config.py`) is justified against the target model's parameter budget in `report/phase1/figures/tables.md`'s "Vocabulary Size Selection" section. Change the constant and re-run to reconsider -- every size is already trained, no retraining needed.

## Corpus, perplexity filter, and reasoning dataset

The full raw and processed pretraining corpora (~35GB), the calibrated KenLM perplexity filter binaries (~200MB/language), and the Phase 3 synthetic reasoning datasets are all too large (or simply not appropriate) for git, and live in a public Hugging Face repo instead:

**https://huggingface.co/shrey1211/lma-indic-models-shrey715**

This repo is public and ungated -- open the link directly, no access request needed.

The reasoning dataset specifically is small (~12MB/language) but is a *generated* artifact, not source data -- `<lang>/reasoning/generate.py` reproduces it byte-identically from a fixed seed in well under a second, so it's gitignored and pushed to HF the same way as everything else here, rather than committed. Each language's own synthetic comparative/transitive-reasoning finetuning set is generated programmatically -- never downloaded, never machine-translated -- so ground truth is always structurally known: six attribute domains (age, height, weight, speed, price, distance) x six template families (pairwise, transitive-3, 4/5-hop chains, numeric-multi), ~18,000 examples/language, 70/15/15 split. Leakage is a hard, machine-verified gate, not a convention: disjoint entity-name pools per split, exact-prompt-string dedup across splits, and a full held-out relation *structure* (`chain_5hop`, never seen in train/val) for a genuine structural-generalization test -- see `scripts/processing/synthetic/check_no_leakage.py` and each language's `reasoning/data/generation_stats.json` (also on the HF repo) for the actual verified numbers, not an asserted claim.

## Models and checkpoints

Decoder-only, Pre-LN Transformer, built entirely from raw PyTorch primitives (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout` -- no `nn.Transformer*`, no `nn.MultiheadAttention`, no HuggingFace model classes) -- see `scripts/model/transformer.py`. 7 layers, `d_model=512`, 8 heads, ~26.5M parameters, identical architecture for both languages; only data, tokenizer, and resulting weights differ. A bonus ablation (learned positional embeddings removed) was run to completion for *both* languages, exceeding the assignment's one-language minimum.

Pretrained, NoPE-ablation, and (Phase 3) reasoning-finetuned checkpoints all live on the HF repo above under `checkpoints/<lang>{,_no_pos_emb,_finetune}/latest.pt` (too large for GitHub -- no git-lfs in this project), with per-variant metrics and a loading snippet in that repo's own `checkpoints/README.md`.

## Reports

- [`report/phase1/report.tex`](report/phase1/report.tex) -- data pipeline, corpus stats, tokenizer sweep.
- [`report/phase2/report.tex`](report/phase2/report.tex) -- pretraining results, generation quality, attention analysis, resource comparison, NoPE ablation.
- [`report/phase3/report.tex`](report/phase3/report.tex) -- reasoning finetuning results (including answer-restricted scoring, separating decoding failure from reasoning failure), pretrained-vs-finetuned attention comparison, final Model H vs Model L discussion, and a full Phase 1-2 consolidation (data/tokenizer, architecture/pretraining/attention, NoPE ablation) so this report stands on its own.

Every table/figure is generated live from real pipeline output (`scripts/processing/phase1_figs.py`, `phase2_figs.py`), never hand-asserted. Compile with `xelatex`/`lualatex`, not `pdflatex` -- the reports embed raw Devanagari text via a bundled Noto Sans Devanagari font.
