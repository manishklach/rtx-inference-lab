# DistilGPT2 inference lab

With CUDA-enabled PyTorch installed, install `transformers==4.57.6` and run
`python bench.py > rtx3090.jsonl`. The first run downloads the pinned weights.
The first JSON line identifies the device and workload. Each subsequent line
contains every timed repetition and aggregate output tokens per second.

The reference engine reprocesses the entire prefix at each step. The second
engine allocates contiguous key/value storage for each layer and writes each
new position once. Comparing both at batch size one isolates KV reuse. Raising
the batch size then shares each weight read across multiple requests, at the
cost of more KV memory and work per decoding step.

Both paths run the same weights and greedy decoding. Before timing, the script
compares four generated tokens for two prompts against Hugging Face's decoder.
Each configuration is warmed up separately. Timing covers cache allocation,
prefill, decoding, and final GPU synchronization. Only output tokens contribute
to throughput. Prompts are fixed-length seeded synthetic token IDs. EOS does
not terminate a request early. Timing excludes loading and tokenization.

The GPU default processes 64 requests with 32 input and 32 output tokens each.
This experiment measures offline throughput. It does not measure arrival
queues, TTFT, inter-token latency, paged allocation, or prefix sharing.

## Qwen3-0.6B comparison

The Qwen benchmark uses Huang's `rung-02-kv-cache` and `rung-10-compile`
tags in separate checkouts, and our dense static-batch port in `qwen_dense.py`.
The run used one Runpod RTX 3090 in EU-CZ-1, BF16, Python 3.14, PyTorch
2.15.0+cu132, FlashInfer 0.7.3, and the Qwen model snapshot
`c1899de289a04d12100db370d81485cdf75e47ca`.

The client and custom engines use the repository's standard-library `rtx_benchmark.py`. Copy it to `/tmp` next to the worker scripts. Only historical runs of Huang's engines need his code on the worker.
On a CUDA 13.2 host, put the final tag in `/tmp/final`, create the
baseline worktree at `/tmp/base`, and run `uv sync --frozen --no-dev` in
the final checkout. Put `qwen_dense.py`, `qwen_stream.py`, and
`qwen_native.py` under `/tmp`. CUDA's nvcc and Ninja must be on PATH
for the final engine's first kernel build. On the client run
`python qwen_client.py ENGINE MODE --host USER@HOST --port PORT --key KEY --known-hosts FILE`.
ENGINE is `base`, `final`, or `ours`. MODE is `burst` or `paced`;
`pipeline` is a separate burst experiment that sends losslessly compressed
token IDs in groups of eight. The output filename contains the engine and mode.

Each invocation warms a fresh engine with a disjoint prompt before timing.
All 100 seed-0 requests use Huang's generator (512 input and 128 output
length targets, range ratio 0.8, greedy decoding, model EOS respected).
Burst starts all requests together. Paced replays the seed-0 Poisson trace
at 1.8 requests/s. Client timing starts before prompt serialization
and ends on receipt of the last token event. TTFT is measured from scheduled
arrival. ITL percentiles pool gaps within requests. Events share a persistent
SSH stream and may reach the client together. The inputs and outputs are
token IDs. Model setup, SSH connection setup, and text tokenization are
outside the timer. Every client JSON contains the output IDs and per-token
receipt timestamps. Only generated tokens count toward throughput.

For on-pod controls, run the corresponding tag's benchmark from its checkout.
`qwen_native.py ENGINE MODE` uses Huang's driver with the same disjoint
warmup as the client. The baseline worker control used the tag's stock
`bench.py` warmup (the first measured prompt). `qwen_check.py` compares
up to eight positions per burst response to Hugging Face's BF16 greedy
prediction, conditioned on each engine's own previous tokens.
