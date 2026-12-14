# LLM Engine

An inference engine that serves a language model to many users at once on one GPU, streaming generated text back over an OpenAI-compatible API.

## Requests and steps

**Request**:
One client's generation job: a prompt, its sampling settings and the tokens generated so far.
_Avoid_: Job, query, sequence (when meaning the whole job)

**Step**:
One call of the model over every scheduled request, producing at most one new token per decoding request.
_Avoid_: Iteration, tick, forward pass (when meaning the whole scheduling round)

**Prefill**:
Running a request's prompt through the model to fill its KV cache and produce its first token.
_Avoid_: Prompt processing, context encoding

**Chunked prefill**:
Prefill split across several steps so a long prompt does not stall other requests' decoding.

**Decode**:
Producing one new token for a request in a step, after its prefill is done.
_Avoid_: Generation phase

**Preemption**:
Removing a running request from the batch to free KV cache memory, to be resumed later.
_Avoid_: Eviction (reserved for prefix cache blocks)

## Memory

**KV cache**:
The stored keys and values of every past token of every running request, kept so they are not recomputed each step.

**Block**:
A fixed-size slice of the KV cache holding a fixed number of tokens' keys and values.
_Avoid_: Page (except when naming the technique, "paged KV cache")

**Block table**:
A request's ordered list of the blocks holding its KV cache.

**Prefix caching**:
Reusing the blocks of an earlier request whose tokens start the same way as a new request's prompt.

## Batching

**Static batching**:
A batch whose requests start together and leave together.

**Continuous batching**:
A batch rebuilt at every step, so finished requests leave and waiting ones join immediately.
_Avoid_: In-flight batching, iteration-level scheduling

## Measurement

**Baseline engine**:
An existing engine (vLLM, SGLang, llama.cpp) measured with the same method, for comparison.
_Avoid_: Competitor, reference engine

**Correctness reference**:
Hugging Face Transformers' greedy generation on the same weights, against which outputs are checked.
_Avoid_: Baseline (that word is for speed comparisons)

**TTFT**:
Time to first token: from sending a request to receiving its first generated token.

**TPOT**:
Time per output token: the average gap between a request's tokens after the first.
_Avoid_: ITL (inter-token latency is the per-gap distribution, not the average)

**Goodput**:
Requests per second that meet every latency target.

**SLO**:
A latency target a request must meet to count toward goodput.
