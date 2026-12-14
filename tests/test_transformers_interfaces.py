"""What the engine needs from the pinned Transformers version (ADR 0002).

A tiny random-weight Qwen3 on CPU: nothing is downloaded.
"""

from typing import Any

import pytest
import torch
from transformers import AttentionInterface, AttentionMaskInterface, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

ATTENTION_NAME = "engine_test"
NUM_LAYERS = 2

TOKENS = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
BLOCK_TABLES = torch.tensor([[0, 1], [2, 3]])


def tiny_qwen3(attention: str) -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    model = Qwen3ForCausalLM(config).eval()
    model.set_attn_implementation(attention)
    return model


@pytest.fixture
def attention_calls() -> list[dict[str, Any]]:
    """Register a custom attention and mask function; return what each attention call received."""
    calls: list[dict[str, Any]] = []

    def attention(module, query, key, value, attention_mask, **kwargs):
        calls.append({"attention_mask": attention_mask, **kwargs})
        return eager_attention_forward(module, query, key, value, attention_mask, **kwargs)

    def causal_mask(*, batch_size, q_length, kv_length, dtype, **kwargs):
        blocked = torch.full((q_length, kv_length), torch.finfo(dtype).min, dtype=dtype)
        return blocked.triu(1).expand(batch_size, 1, -1, -1)

    AttentionInterface.register(ATTENTION_NAME, attention)
    AttentionMaskInterface.register(ATTENTION_NAME, causal_mask)
    return calls


@torch.no_grad()
def test_every_layer_passes_block_tables_to_the_custom_attention_function(attention_calls) -> None:
    tiny_qwen3(ATTENTION_NAME)(TOKENS, use_cache=False, block_tables=BLOCK_TABLES)

    assert len(attention_calls) == NUM_LAYERS
    assert all(call["block_tables"] is BLOCK_TABLES for call in attention_calls)


@torch.no_grad()
def test_custom_attention_and_mask_functions_reproduce_the_built_in_logits(attention_calls) -> None:
    expected = tiny_qwen3("eager")(TOKENS, use_cache=False).logits

    logits = tiny_qwen3(ATTENTION_NAME)(TOKENS, use_cache=False).logits

    assert attention_calls
    torch.testing.assert_close(logits, expected)
