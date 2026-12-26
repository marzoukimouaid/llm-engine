"""Serve the pinned Qwen3-0.6B with SGLang on http://localhost:8000. Stop it with Ctrl+C.

Usage: uv run scripts/serve_sglang.py

The model must already be in the Hugging Face cache: the container never downloads it.
"""

import os
import tomllib
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

# SGLang 1.0.0, tag v1.0.0-runtime (CUDA 13.0).
IMAGE = "lmsysorg/sglang@sha256:3770a68e212566200004d4f526fc1d518762a59f281e83817b8e1220a61ebec0"
CONFIG = Path(__file__).parents[1] / "configs" / "qwen3-0.6b.toml"


def main() -> None:
    model = tomllib.loads(CONFIG.read_text())["model"]
    docker = ["docker", "run", "--rm", "--name", "llm-engine-sglang", "--gpus", "all"]
    docker += ["--ipc", "host", "--publish", "127.0.0.1:8000:8000"]
    docker += ["--volume", f"{HF_HUB_CACHE}:/root/.cache/huggingface/hub:ro"]
    docker += ["--env", "HF_HUB_OFFLINE=1"]
    sglang = ["sglang", "serve", "--model-path", model["id"], "--revision", model["revision"]]
    sglang += ["--host", "0.0.0.0", "--port", "8000", "--dtype", "bfloat16"]
    # Small enough for an 8 GB GPU that also drives the display.
    # The memory fraction covers only weights and KV cache, unlike vLLM's --gpu-memory-utilization.
    sglang += ["--context-length", "4096", "--mem-fraction-static", "0.5"]
    os.execvp("docker", [*docker, IMAGE, *sglang])


if __name__ == "__main__":
    main()
