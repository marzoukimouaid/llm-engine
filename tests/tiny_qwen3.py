"""A tiny random-weight Qwen3 for CPU tests: nothing is downloaded."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

NUM_LAYERS = 2


def tiny_qwen3(attention: str = "eager") -> Qwen3ForCausalLM:
    """Build the model; the weights are the same on every call."""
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
