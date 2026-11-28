"""A local Hugging Face model as an evaluation client (needs torch, transformers and the weights)."""

from __future__ import annotations

from tonguetied.clients import Client
from tonguetied.data.generate import Example
from tonguetied.turns import Turn


def hf_local(model_id: str, max_new_tokens: int = 320) -> Client:
    """A local Hugging Face model, greedy, on MPS, CUDA or CPU (install torch and transformers first)."""
    import threading

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tonguetied.rl import render_prompt
    from tonguetied.turns import from_text

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
    lock = threading.Lock()  # one generation at a time on a single device

    def ask(example: Example) -> Turn:
        prompt = render_prompt(tokenizer, example)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with lock, torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
        return from_text(text.split("<|im_end|>")[0])

    return ask
