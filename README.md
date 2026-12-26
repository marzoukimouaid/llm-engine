# LLM Engine

An inference engine that serves a language model to many users at once on one GPU, streaming generated text back over an OpenAI-compatible API. It is built to learn how such engines work and to measure each part, and it will be compared with vLLM, SGLang and llama.cpp measured the same way.

The engine will reuse the Qwen3 model code from Hugging Face Transformers. The KV cache, scheduler, batching, sampling and API will be this project's own.

**Status:** early. The project is being set up and there is no engine code yet.

## Development

Needs [uv](https://docs.astral.sh/uv/), which installs the right Python version and every dependency. This includes the CUDA build of PyTorch, so the first `uv sync` is a large download.

```bash
uv sync
uv run pre-commit install
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest
```

Tests that need a GPU are skipped by default. Run them with `uv run pytest -m gpu`. The first run downloads [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) from Hugging Face.

## Baseline engines

vLLM and SGLang each serve the same pinned Qwen3-0.6B from an official Docker image. This needs Docker with access to an NVIDIA GPU, and the model already in the Hugging Face cache (the GPU tests above download it).

Start one server:

```bash
uv run scripts/serve_vllm.py
uv run scripts/serve_sglang.py
```

Then, from a second terminal, check that it answers:

```bash
uv run scripts/check_server.py
```

## License

[Apache-2.0](LICENSE)
