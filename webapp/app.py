"""
app.py (webapp)

Purpose: Minimal Gradio chat demo -- load a trained Hindi/Nepali checkpoint
and generate text from a user-typed prompt, so the Phase 2/3 models can
actually be poked at interactively rather than only read about in the
report. Reuses the project's own model/tokenizer/checkpoint code directly
(no duplicated loading logic); lives in its own top-level directory since
it's a demo tool, not a graded deliverable.

These are base (not instruction-tuned) language models: they continue a
prompt rather than "answer" it. The chat UI is just a convenient way to send
one prompt at a time and see the continuation -- there is no real multi-turn
memory (each turn's prompt is generated from independently, matching how
these models were actually trained and evaluated in report/phase2/report.tex).

Checkpoint variant (Phase 3 addition): a second Radio picks the Phase 2
pretrained checkpoint (free continuation) vs. the Phase 3 reasoning-finetuned
one (checkpoints_finetune/latest.pt) -- the two are genuinely different
weights for genuinely different behavior (the finetuned model expects a
comparative-reasoning prompt ending in the language's ANSWER_PREFIX and
produces a short entity-name answer, not open continuation), so this is not
just a label change. Both are cached in-process per (lang, variant).

Errors during generation are returned as the chat response text itself,
not swallowed silently -- if generation fails, that failure is visible in
the UI, not just an empty bubble.

Usage:
    uv run python webapp/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root))

import gradio as gr
import sentencepiece as spm
import torch

from scripts.common.checkpoint import load_checkpoint, peek_checkpoint_config
from scripts.eval.eval_reasoning import generate_answer
from scripts.model.transformer import MonolingualDecoderLM

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
_loaded_models: dict[tuple[str, str], tuple[MonolingualDecoderLM, spm.SentencePieceProcessor, int]] = {}


def get_model(lang: str, variant: str) -> tuple[MonolingualDecoderLM, spm.SentencePieceProcessor, int]:
    """
    Purpose: Load (and cache in-process) one language's checkpoint.
    Parameters:
        lang: "hindi" or "nepali".
        variant: "pretrained" (Phase 2 base LM, checkpoints/latest.pt) or
            "finetuned" (Phase 3 reasoning-finetuned, checkpoints_finetune/latest.pt).
    Return: (model, tokenizer, step) -- step is the checkpoint's training step, for display.
    """
    cache_key = (lang, variant)
    if cache_key in _loaded_models:
        return _loaded_models[cache_key]

    if lang == "hindi":
        from hindi.configs.config import get_model_config, get_paths
    else:
        from nepali.configs.config import get_model_config, get_paths

    paths = get_paths()
    checkpoint_dir = paths["checkpoint_dir"] if variant == "pretrained" else paths["finetune_checkpoint_dir"]
    checkpoint_path = checkpoint_dir / "latest.pt"

    model_config = get_model_config()
    model_config.use_pos_emb = peek_checkpoint_config(checkpoint_path).get("use_pos_emb", True)
    model = MonolingualDecoderLM(model_config).to(DEVICE)
    meta = load_checkpoint(checkpoint_path, model, map_location=DEVICE)
    model.eval()

    tokenizer = spm.SentencePieceProcessor(model_file=str(paths["tokenizer_model"]))
    _loaded_models[cache_key] = (model, tokenizer, meta.step)
    return _loaded_models[cache_key]


def respond(message: str, history: list, lang_label: str, checkpoint_label: str, temperature: float, max_new_tokens: float) -> str:
    """
    Purpose: gr.ChatInterface callback -- tokenize the prompt, generate a
        continuation with the selected language/checkpoint's model, decode
        it back. Any failure is returned as visible response text rather
        than raised (a raised exception inside a Gradio callback just shows
        a generic error toast, easy to miss -- this way the failure reason
        is right there in the chat).
    Parameters:
        message: The user's latest prompt.
        history: Prior turns (unused -- these are base LMs, no chat memory).
        lang_label: "Hindi" or "Nepali", from the Radio input.
        checkpoint_label: "Pretrained" or "Reasoning-finetuned", from the Radio input.
        temperature: Sampling temperature.
        max_new_tokens: Number of tokens to generate.
    Return: The generated continuation (or an error/empty-input message).
    """
    lang = "hindi" if lang_label == "Hindi" else "nepali"
    variant = "pretrained" if checkpoint_label == "Pretrained" else "finetuned"
    try:
        model, tokenizer, _ = get_model(lang, variant)
        if not tokenizer.encode(message, out_type=int):
            return "(empty prompt after tokenization -- type something first)"

        with torch.no_grad():
            continuation = generate_answer(model, tokenizer, message, DEVICE, max_new_tokens=int(max_new_tokens), temperature=float(temperature))
        return continuation if continuation.strip() else "(model generated an empty continuation -- try a longer prompt or higher temperature)"
    except Exception as e:
        return f"Error during generation: {type(e).__name__}: {e}"


demo = gr.ChatInterface(
    fn=respond,
    additional_inputs=[
        gr.Radio(["Hindi", "Nepali"], value="Hindi", label="Language"),
        gr.Radio(["Pretrained", "Reasoning-finetuned"], value="Reasoning-finetuned", label="Checkpoint"),
        gr.Slider(0.1, 1.5, value=0.1, step=0.1, label="Temperature"),
        gr.Slider(16, 256, value=64, step=16, label="Max new tokens"),
    ],
    title="Hindi / Nepali Language Model Demo",
)

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
