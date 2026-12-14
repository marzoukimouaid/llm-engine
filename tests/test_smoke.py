"""CPU smoke test: a tiny random-weight Qwen3 generates greedily through Transformers."""

import torch
from transformers import Qwen3ForCausalLM

from tiny_qwen3 import tiny_qwen3

PROMPTS = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
NEW_TOKENS = 8


def generate_greedily(model: Qwen3ForCausalLM) -> torch.Tensor:
    # Transformers types generate() with a protocol that its own Qwen3 class doesn't satisfy.
    output = model.generate(  # pyright: ignore[reportAttributeAccessIssue]
        PROMPTS,
        attention_mask=torch.ones_like(PROMPTS),
        do_sample=False,
        max_new_tokens=NEW_TOKENS,
    )
    assert isinstance(output, torch.Tensor)
    return output


def test_greedy_generation_appends_new_tokens_to_every_prompt() -> None:
    output = generate_greedily(tiny_qwen3())

    assert output.shape == (2, 4 + NEW_TOKENS)
    assert torch.equal(output[:, :4], PROMPTS)


def test_greedy_generation_gives_the_same_tokens_on_every_run() -> None:
    # One model for both runs: building it resets the random seed, which would hide sampling.
    model = tiny_qwen3()

    assert torch.equal(generate_greedily(model), generate_greedily(model))
