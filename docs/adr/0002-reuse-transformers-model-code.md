# Reuse Transformers' Qwen3 model code; own everything around it

The engine loads Qwen3 weights and layer modules from Hugging Face Transformers and plugs its own attention function into Transformers' attention interface, so the paged KV cache, block tables, scheduler, batching, sampler and API are this project's own code. Transformers' built-in continuous batching, paged cache, `generate_batch` and `transformers serve` are deliberately not used, even though they would work: the point is to build and measure those parts here.

## Consequences

- Per-layer Python overhead in Transformers' modules may dominate decode time for small models or block CUDA graphs. If profiles show this, revisit and write an own Qwen3 module.
