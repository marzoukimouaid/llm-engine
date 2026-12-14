"""The real Qwen3-0.6B generates greedily on the GPU through Transformers.

This is the start of the correctness reference. The first run downloads the model.
"""

import tomllib
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

CONFIG = Path(__file__).parents[1] / "configs" / "qwen3-0.6b.toml"
PROMPT = "The capital of France is"
NEW_TOKENS = 16


@pytest.mark.gpu
def test_qwen3_generates_the_same_non_empty_text_on_every_run() -> None:
    pinned = tomllib.loads(CONFIG.read_text())["model"]
    tokenizer = AutoTokenizer.from_pretrained(pinned["id"], revision=pinned["revision"])
    model = Qwen3ForCausalLM.from_pretrained(
        pinned["id"], revision=pinned["revision"], dtype=torch.bfloat16
    )
    # Transformers wraps to() in a way that hides its signature from Pyright.
    model.to("cuda")  # pyright: ignore[reportArgumentType]
    prompt = tokenizer(PROMPT, return_tensors="pt").to("cuda")

    def generate_greedily() -> torch.Tensor:
        # Transformers types generate() with a protocol that its own Qwen3 class doesn't satisfy.
        output = model.generate(  # pyright: ignore[reportAttributeAccessIssue]
            **prompt, do_sample=False, max_new_tokens=NEW_TOKENS
        )
        return output[0, prompt["input_ids"].shape[1] :]

    first, second = generate_greedily(), generate_greedily()

    assert tokenizer.decode(first, skip_special_tokens=True).strip()
    assert torch.equal(first, second)
