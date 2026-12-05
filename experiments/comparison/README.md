# Four-way RTX 3090 burst comparison

The two runtime adapters and the two lab policies share one client, binary prompt codec, four SSH upload lanes, and a streamed binary response. The timer starts before prompt serialization. Each engine receives the pinned BF16 Qwen3-0.6B checkpoint, greedy decoding, model EOS, and the same 100 seed-0 requests (50,530 input IDs). The v0.3 policy retains its own shortest-first ordering. Prefix caching and speculative decoding are off. Each measured burst follows a disjoint seed-77 warmup on a fresh engine. A balanced rotation uses each engine once per block and balances positions over four blocks. Historical release runs used different warmups.

## Matched RTX 3090 results

Eight balanced blocks ran on one 24 GB RTX 3090 (370 W limit, driver 595.112.07). All 32 measured bursts passed the request, timestamp, length and EOS checks. A separate four-engine smoke block preceded measurement. Each cell is the median of eight per-burst statistics at the streaming client.

| Configuration | Output tok/s | Median TTFT | p99 TTFT | p99 inter-token gap | Generated IDs per burst |
|---|---:|---:|---:|---:|---:|
| Lab shortest-first, single upload | 3,279 | 562 ms | 1,233 ms | 129 ms | 9,318.5 |
| Lab large initial prefill | 3,254 | 807 ms | 1,323 ms | 89 ms | 9,452 |
| vLLM 0.11.0 | 2,883 | 788 ms | 1,369 ms | 79 ms | 9,064 |
| SGLang 0.5.6 | 2,358 | 820 ms | 1,365 ms | 107 ms | 9,050.5 |

Shortest-first had the highest median throughput and shortest first-token waits. The large initial prefill gave up 25 tok/s and shortened the p99 inter-token gap by 40 ms. vLLM delivered the smoothest tail by this client receipt metric. Frames can coalesce multiple tokens. Greedy outputs can vary across engines and batches, so generated counts differ even with identical inputs and limits. Results describe the pinned configurations behind the shared adapter.

[Raw traces and runtime environments](results/rtx3090/). Recompute with the following command from the repository root.

    python experiments/comparison/compare.py --report --blocks 8 --out experiments/comparison/results/rtx3090

## Local verification

From the repository root with NumPy installed:

    python experiments/comparison/smoke.py
    python experiments/comparison/compare.py --dry-run --blocks 4 --out results/3090
    python experiments/comparison/prefix_opportunity.py

The smoke test sends the complete seeded burst over four loopback sockets, exercises the worker with multi-token chunks and EOS, and checks the reporting code against archived v0.4.0 client measurements. The four-engine GPU smoke run also passed on the measured pod. The loopback timings are excluded from performance results.

## Worker preparation on a funded pod

Use one SSH-accessible RTX 3090 for the entire matrix. Prepare the custom engine and /tmp/final/.venv from the [v0.4 reproduction guide](../v04/README.md). Copy this branch's wire.py, burst_policy.py, qwen_compact.py and qwen_kernels.py to /tmp. Copy experiments/comparison/worker.py to /tmp/comparison_worker.py. Copy rtx_benchmark.py to /tmp alongside the workers. On a compatible Linux/CUDA image prepare separate environments, for example:

    python3.12 -m venv /tmp/vllm-venv
    /tmp/vllm-venv/bin/pip install vllm==0.11.0
    python3.12 -m venv /tmp/sglang-venv
    /tmp/sglang-venv/bin/pip install sglang==0.5.6

Use a driver compatible with the installed wheels and Ampere-capable attention kernels. Record the image digest, GPU, power limit, driver and pip freeze from all three environments with the results. SGLang uses Triton attention. The pinned releases are starting configurations for this Qwen experiment. Record any compatibility changes before collecting all four rows. The external workers reserve stdout for binary data and route framework logs to stderr.

## Run and report

    python experiments/comparison/compare.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 1 --out results/gpu-smoke
    python experiments/comparison/compare.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 8 --out results/3090
    python experiments/comparison/compare.py --report --blocks 8 --out results/3090

Use a fresh results directory for each run. All four rows must pass the one-block smoke, including EOS/length validation. The report computes generated IDs per second through final client receipt, p50 and p99 first-token time from simultaneous arrival, pooled p99 gap between successive receipts **within each request**, and generated count. Each summary cell is the median across bursts. Traces preserve request IDs, output IDs and client receipt times. Tokens received in one frame share a timestamp. The external worker records native chunk sizes to expose coalescing. This measures engines behind the same streaming adapter rather than their HTTP production stacks.

## Four-engine shared-prefix comparison

[All 128 measured bursts and the sixteen-condition results table](results/rtx3090-shared/README.md).

Use the same three environments and SSH transport described above. Copy both prefix_cache.py and experiments/comparison/peak_vram.py into /tmp beside wire.py and comparison_worker.py. One block covers all 16 combinations. The runner validates existing traces before resuming the same experiment on the same pod.

    python experiments/comparison/shared_prefix.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 8 --out results/shared
    python experiments/comparison/shared_prefix.py --report --blocks 8 --out results/shared

All requests upload their full prompt. Each burst starts a fresh worker and warms it on a disjoint workload. Cold and primed refer to prefix state after model warmup. The external engines clear reusable warmup entries before cache-on trials. Both primed conditions run a separate request with the 384-token prefix before timing. Hit rate counts measured requests with any restored prompt tokens. Token reuse divides the actual restored count by the 51,443 input IDs. vLLM supplies num_cached_tokens, SGLang supplies cached_tokens, and the lab policies count restored KV snapshots. Peak VRAM samples whole-device used memory through NVML approximately every 10 ms from benchmark readiness to burst completion. It includes framework reservations and can miss shorter peaks.

## Prefix-cache experiment

Our decoder reuses each active request's KV history and returns its slot at completion. Both historical policies run here with prefix reuse disabled. The separate [v0.5 cache experiment](../prefix/README.md) enables cross-request reuse. The standalone opportunity scan counts exact 16-token block prefixes available from *prior* requests, assuming ordered sequential processing, unlimited capacity and no evictions. Random seed-0 prompts have zero reusable blocks. With a shared 384-token prefix the ceiling is 38,016 reusable input tokens out of 51,443. Simultaneous arrivals may have lower reuse before any request publishes a cache entry.

The v0.5 implementation retains immutable snapshots and copies them into private dense slots on a hit. A paged implementation could share prefix blocks by reference. Include model revision and position context in the cache identity. Verify first-token logits and greedy outputs against cache-off runs before timing. For warm trials prime the common prefix once with a distinct suffix. Measure actual reused prompt tokens / total prompt tokens, requests with a hit / total requests, evictions, peak VRAM and all four latency/throughput metrics. Keep the uncached random burst as the control.

## Inkling 2 Mini on B300 or H200

Start with a single B300, TP=1, pinned Inkling-capable vLLM build and a pinned checkpoint. The published recipe also reports H200 verification. The model uses looped MoE layers, per-pass state and mixed NVFP4/MXFP8 weights. A Qwen-specific decoder port would need new model support; scheduler experiments can start on the upstream runtime. [Model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) Ã‚Â· [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)

Use inkling.sh with the recipe-compatible environment, separate from the RTX 3090 environments. Set INKLING_REVISION to a model commit. Run baseline in one shell and bench in a second with RESULT_DIR set. Stop the baseline, run dspark, and repeat bench with a new directory. Warm each server before recording trials. The script uses realistic SPEED-Bench chat prompts because draft acceptance depends on content. Compare concurrency 1 and 16, report generated counts, draft acceptance, quality checks, output tok/s and first-token latency. Chat streaming can bundle verified speculative tokens; describe client ITL using the upstream benchmark's chunk semantics. For a hardware comparison use the same build, checkpoint, settings and prompts on the H200. This experiment has not run on either GPU.
