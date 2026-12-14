"""Serve the pinned Qwen3-0.6B with vLLM on http://localhost:8000. Stop it with Ctrl+C.

Usage: uv run scripts/serve_vllm.py

The model must already be in the Hugging Face cache: the container never downloads it.
"""

import os
import tomllib
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

# vLLM 0.35.0, tag v0.35.0-x86_64-zstd.
IMAGE = "vllm/vllm-openai@sha256:3a146a30ea343f243a5339eccb44a69d7a33e4ef4e8dbab9895e5990564d8e45"
CONFIG = Path(__file__).parents[1] / "configs" / "qwen3-0.6b.toml"


def main() -> None:
    model = tomllib.loads(CONFIG.read_text())["model"]
    docker = ["docker", "run", "--rm", "--name", "llm-engine-vllm", "--gpus", "all"]
    docker += ["--ipc", "host", "--publish", "127.0.0.1:8000:8000"]
    docker += ["--volume", f"{HF_HUB_CACHE}:/root/.cache/huggingface/hub:ro"]
    docker += ["--env", "HF_HUB_OFFLINE=1", "--env", "VLLM_NO_USAGE_STATS=1"]
    vllm = [model["id"], "--revision", model["revision"], "--tokenizer-revision", model["revision"]]
    vllm += ["--dtype", "bfloat16"]
    # Small enough for an 8 GB GPU that also drives the display.
    vllm += ["--max-model-len", "4096", "--gpu-memory-utilization", "0.5"]
    os.execvp("docker", [*docker, IMAGE, *vllm])


if __name__ == "__main__":
    main()
