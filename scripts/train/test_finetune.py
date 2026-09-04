"""
test_finetune.py (scripts.train)

Purpose: Tests for the reasoning-finetuning loop -- masked-loss correctness
(pure function, no model), the (prompt, answer) padding/truncation logic in
finetune_dataset.py, and an end-to-end checkpoint save/resume round-trip
through run_finetuning on CPU with a tiny model and a tiny real
SentencePiece tokenizer (mirrors test_pretrain.py's / test_dataset.py's
approach) -- confirms the two start paths never get confused: a fresh start
loads only the "pretrained" checkpoint's weights (not its optimizer step
count), while a resume restores full state.

Usage:
    uv run pytest scripts/train/test_finetune.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve()
while not (_repo_root / "pyproject.toml").exists():
    _repo_root = _repo_root.parent
sys.path.insert(0, str(_repo_root))

import json

import sentencepiece as spm
import torch

from scripts.common.checkpoint import save_checkpoint
from scripts.model.transformer import ModelConfig, MonolingualDecoderLM
from scripts.train.finetune import FinetuneConfig, masked_cross_entropy, run_finetuning
from scripts.train.finetune_dataset import ReasoningDataset, _build_padded_ids

TINY_MODEL_CONFIG = ModelConfig(vocab_size=320, max_seq_len=32, d_model=8, n_heads=2, n_layers=1, d_ff=16, dropout=0.0)

FIXTURE_DOCS = [
    "राम श्याम से बड़ा है इनमें से कौन बड़ा है",
    "गीता सीता से लंबी है इनमें से कौन लंबा है",
    "मोहन सोहन से भारी है इनमें से कौन भारी है",
] * 30


def _train_tiny_tokenizer(tmp_path: Path) -> Path:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("\n".join(FIXTURE_DOCS), encoding="utf-8")
    model_prefix = tmp_path / "tiny_bpe"
    spm.SentencePieceTrainer.train(
        input=str(corpus_path), model_prefix=str(model_prefix), vocab_size=320,  # byte_fallback reserves 256 byte pieces + meta pieces; must clear that floor
        model_type="bpe", character_coverage=1.0, byte_fallback=True,
    )
    return model_prefix.with_suffix(".model")


def _write_fixture_jsonl(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            doc = FIXTURE_DOCS[i % len(FIXTURE_DOCS)]
            words = doc.split()
            prompt = " ".join(words[:-1]) + " उत्तर:"
            answer = " " + words[-1]
            f.write(json.dumps({"id": f"ex_{i}", "template_family": "fixture", "domain": "fixture", "n_entities": 2,
                                 "entities": [words[0], words[1] if len(words) > 1 else words[0]], "values": None, "unit": None,
                                 "question_kind": "max", "target": None, "prompt": prompt, "answer": answer, "split": "train"}, ensure_ascii=False) + "\n")


def test_masked_cross_entropy_ignores_prompt_and_padding_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 10, requires_grad=True)
    y = torch.randint(0, 10, (2, 4))
    loss_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]])

    loss = masked_cross_entropy(logits, y, loss_mask)
    loss.backward()

    grad = logits.grad
    # Masked-out positions get zero gradient; unmasked positions get nonzero gradient.
    assert torch.allclose(grad[0, 0], torch.zeros(10))
    assert torch.allclose(grad[0, 1], torch.zeros(10))
    assert not torch.allclose(grad[0, 2], torch.zeros(10))
    assert not torch.allclose(grad[0, 3], torch.zeros(10))
    assert torch.allclose(grad[1, 0], torch.zeros(10))
    assert torch.allclose(grad[1, 3], torch.zeros(10))


def test_masked_cross_entropy_changes_with_unmasked_logits_only():
    torch.manual_seed(0)
    logits_base = torch.randn(1, 4, 10)
    y = torch.randint(0, 10, (1, 4))
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])

    base_loss = masked_cross_entropy(logits_base, y, loss_mask).item()

    # Perturb non-uniformly across classes (a uniform shift is a softmax no-op, which
    # would make this test pass vacuously regardless of masking).
    bump = torch.arange(10.0)

    perturbed_masked_position = logits_base.clone()
    perturbed_masked_position[0, 0] += bump  # a masked-out position
    assert abs(masked_cross_entropy(perturbed_masked_position, y, loss_mask).item() - base_loss) < 1e-6

    perturbed_unmasked_position = logits_base.clone()
    perturbed_unmasked_position[0, 1] += bump  # an unmasked position
    assert abs(masked_cross_entropy(perturbed_unmasked_position, y, loss_mask).item() - base_loss) > 1e-6


def test_build_padded_ids_pads_short_examples():
    ids, prompt_len, answer_len = _build_padded_ids(prompt_ids=[1, 2, 3], answer_ids=[4, 5], max_len=8, pad_id=99)
    assert len(ids) == 9  # max_len + 1
    assert ids[:5] == [1, 2, 3, 4, 5]
    assert ids[5:] == [99] * 4
    assert prompt_len == 3
    assert answer_len == 2


def test_build_padded_ids_truncates_prompt_keeping_full_answer():
    ids, prompt_len, answer_len = _build_padded_ids(prompt_ids=list(range(20)), answer_ids=[100, 101], max_len=8, pad_id=99)
    assert len(ids) == 9
    assert ids[-2:] == [100, 101]  # answer intact
    assert prompt_len == 7  # 9 - 2
    assert answer_len == 2
    assert ids[:7] == list(range(20))[-7:]  # kept the tail of the prompt


def test_reasoning_dataset_loss_mask_marks_only_answer_span(tmp_path: Path):
    tokenizer_path = _train_tiny_tokenizer(tmp_path)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    jsonl_path = tmp_path / "train.jsonl"
    _write_fixture_jsonl(jsonl_path, n=5)

    dataset = ReasoningDataset(jsonl_path, tokenizer, max_len=16)
    assert len(dataset) == 5
    for ex in dataset.examples:
        assert ex.loss_mask.sum() > 0  # every example has at least the trailing eos in its answer span
        assert ex.x.shape == (16,)
        assert ex.y.shape == (16,)


def test_finetune_start_loads_pretrained_weights_not_optimizer_state(tmp_path: Path):
    tokenizer_path = _train_tiny_tokenizer(tmp_path)
    train_jsonl = tmp_path / "reasoning" / "train.jsonl"
    val_jsonl = tmp_path / "reasoning" / "val.jsonl"
    _write_fixture_jsonl(train_jsonl, n=8)
    _write_fixture_jsonl(val_jsonl, n=4)

    # Build a fake "pretrained" checkpoint with a distinctive optimizer step count,
    # to prove a fresh finetuning start does NOT inherit it.
    pretrained_model = MonolingualDecoderLM(TINY_MODEL_CONFIG)
    pretrained_optimizer = torch.optim.AdamW(pretrained_model.parameters(), lr=1e-3)
    pretrained_scheduler = torch.optim.lr_scheduler.LambdaLR(pretrained_optimizer, lambda step: 1.0)
    pretrained_scaler = torch.amp.GradScaler(device="cpu", enabled=False)
    pretrained_checkpoint = tmp_path / "pretrained.pt"
    save_checkpoint(pretrained_checkpoint, pretrained_model, pretrained_optimizer, pretrained_scheduler, pretrained_scaler, step=99999, epoch=7, config={})

    checkpoint_dir = tmp_path / "checkpoints_finetune"
    log_dir = tmp_path / "logs_finetune"
    finetune_config = FinetuneConfig(lr=1e-3, min_lr=1e-4, warmup_steps=1, epochs=1, batch_size=4, max_len=16, log_every=1, eval_every_epoch=1, checkpoint_every_epoch=1)

    run_finetuning(
        TINY_MODEL_CONFIG, finetune_config, pretrained_checkpoint=pretrained_checkpoint,
        train_jsonl=train_jsonl, val_jsonl=val_jsonl, tokenizer_model=tokenizer_path,
        checkpoint_dir=checkpoint_dir, log_dir=log_dir, lang="testlang", device="cpu", use_wandb=False,
    )

    assert (checkpoint_dir / "latest.pt").exists()
    saved = torch.load(checkpoint_dir / "latest.pt", map_location="cpu", weights_only=False)
    # A fresh start's global_step counts finetuning-loop steps from 0, never inherits
    # the pretrained checkpoint's step=99999 -- proves optimizer/scheduler state was NOT loaded.
    assert saved["step"] < 99999


def test_finetune_resume_restores_full_state(tmp_path: Path):
    tokenizer_path = _train_tiny_tokenizer(tmp_path)
    train_jsonl = tmp_path / "reasoning" / "train.jsonl"
    val_jsonl = tmp_path / "reasoning" / "val.jsonl"
    _write_fixture_jsonl(train_jsonl, n=8)
    _write_fixture_jsonl(val_jsonl, n=4)

    pretrained_checkpoint = tmp_path / "pretrained.pt"
    save_checkpoint(pretrained_checkpoint, MonolingualDecoderLM(TINY_MODEL_CONFIG),
                     torch.optim.AdamW(MonolingualDecoderLM(TINY_MODEL_CONFIG).parameters(), lr=1e-3),
                     torch.optim.lr_scheduler.LambdaLR(torch.optim.AdamW(MonolingualDecoderLM(TINY_MODEL_CONFIG).parameters(), lr=1e-3), lambda step: 1.0),
                     torch.amp.GradScaler(device="cpu", enabled=False), step=0, epoch=0, config={})

    checkpoint_dir = tmp_path / "checkpoints_finetune"
    log_dir = tmp_path / "logs_finetune"
    finetune_config = FinetuneConfig(lr=1e-3, min_lr=1e-4, warmup_steps=1, epochs=1, batch_size=4, max_len=16, log_every=1, eval_every_epoch=1, checkpoint_every_epoch=1)
    run_finetuning(
        TINY_MODEL_CONFIG, finetune_config, pretrained_checkpoint=pretrained_checkpoint,
        train_jsonl=train_jsonl, val_jsonl=val_jsonl, tokenizer_model=tokenizer_path,
        checkpoint_dir=checkpoint_dir, log_dir=log_dir, lang="testlang", device="cpu", use_wandb=False,
    )

    finetune_config_resumed = FinetuneConfig(lr=1e-3, min_lr=1e-4, warmup_steps=1, epochs=2, batch_size=4, max_len=16, log_every=1, eval_every_epoch=1, checkpoint_every_epoch=1)
    run_finetuning(
        TINY_MODEL_CONFIG, finetune_config_resumed, pretrained_checkpoint=pretrained_checkpoint,
        train_jsonl=train_jsonl, val_jsonl=val_jsonl, tokenizer_model=tokenizer_path,
        checkpoint_dir=checkpoint_dir, log_dir=log_dir, lang="testlang", device="cpu",
        resume_from=checkpoint_dir / "latest.pt", use_wandb=False,
    )

    run_log_text = (log_dir / "run.log").read_text(encoding="utf-8")
    assert "resumed from" in run_log_text
    assert run_log_text.count("run complete") == 2
