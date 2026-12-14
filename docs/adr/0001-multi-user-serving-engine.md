# A multi-user serving engine, not a local model runner

The engine serves many concurrent requests on one GPU, in the style of vLLM and SGLang: paged KV cache, a scheduler, continuous batching and an OpenAI-compatible streaming API, written in Python and PyTorch. It is not a single-user local runner in the style of Ollama or llama.cpp (quantized model files, CPU and GPU offload, model management). llama.cpp is a baseline engine to measure against, and quantization arrives later as a speed technique, not as the core of the design.

## Considered Options

- **Local runner (Ollama or llama.cpp style):** rejected. Its hard problems are low-level C/C++ kernels and file formats, and a new tool in that space ends up mostly packaging around llama.cpp.
