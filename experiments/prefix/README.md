# Cross-request prefix caching

This experiment asks whether skipping repeated prefill pays for the GPU memory traffic needed to restore KV history. The cache is optional and local to one decoder instance, with a fixed model, tokenizer ID space and position origin. Four least-recently-used entries each hold an exact 384-token key and a private snapshot of all layers' prefix keys and values. Each hit copies a snapshot into the request's own dense KV slot. The engine computes the suffix at its absolute positions. Causal attention reads the retained prefix and new suffix using separate query and key sequence lengths.

A miss must finish prefill before another request can consume its entry. Admission ends the current batch when it encounters a duplicate pending prefix. This avoids duplicate work and can also reduce batch size. Prompts of 384 tokens or fewer take the normal path so at least one query produces first-token logits. The implementation matches the entire configured prefix. It does not search arbitrary shorter prefixes. Private slot copies simplify eviction and ownership. They also use bandwidth, and the packed attention path gathers full KV rows into temporary tensors. These costs make latency and peak memory empirical questions.

## Evidence available locally

The seed-0 workload contains 100 requests, 51,443 input IDs, a common 384-token prefix and distinct suffixes. A CPU test uses the production admission and projection paths, small randomly initialized Qwen3 weights, and PyTorch reference attention in place of FlashAttention. In a cold burst, one request populated the cache and 99 reused it. The engine counted 38,016 reused tokens (73.9% of input). Priming once with a separate suffix produced 100 hits and 38,400 reused input tokens. All 300 greedy IDs (three per request) matched cache-off in both conditions. The isolation test overwrites the producer slot, restores its original contents into another use of the slot, and checks LRU eviction. [Local tests](../../tests/test_prefix.py)

## Matched RTX 3090 comparison

Use the [v0.4.0 worker environment](../v04/README.md). Copy this release's rtx_benchmark.py, qwen_compact.py, qwen_kernels.py, prefix_cache.py, experiments/comparison/peak_vram.py, experiments/v03/burst_policy.py and experiments/v02/wire.py to /tmp on the worker. Also copy experiments/prefix/check_gpu.py to /tmp and run the GPU numerical preflight there:

    cd /tmp/final
    .venv/bin/python /tmp/check_gpu.py

Then run from the repository root on the client:

    python experiments/prefix/run.py --dry-run --blocks 1 --out results/prefix-plan
    python experiments/prefix/run.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 1 --out results/prefix-smoke
    python experiments/prefix/run.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 8 --out results/prefix
    python experiments/prefix/run.py --report --blocks 8 --out results/prefix

Each block runs cold/off, cold/on, primed/off and primed/on in balanced order, one fresh worker per burst. A disjoint seed-77 burst warms the engine. Cold starts with no retained prefix. Both primed conditions process the shared prefix plus a separate suffix before timing. Timed requests always upload every input ID. The default policy is wave-fifo. Repeat with --policy mix4096-upload for the other scheduler. Use a fresh output directory for each collection.

The report computes actual request hit rate, fraction of prompt tokens restored, end-to-end generated tok/s, median and p99 TTFT, p99 inter-token gap, generated count and peak allocated/reserved CUDA memory (MiB). Counters exclude warmups. The CUDA allocator peak resets immediately before serving and includes resident model, graphs, KV slots, retained prefixes and timed temporaries. It measures PyTorch allocator usage; driver-wide GPU usage can differ. Raw JSON also records retained snapshot bytes and evictions for cache-on. Results are per-policy medians across bursts. The first GPU results follow below.


## RTX 3090 results for v0.5.1

The tagged worker ran eight balanced blocks (32 bursts) on a 24 GB Runpod Community RTX 3090, 310 W power limit, driver 580.65.06, Torch 2.8.0+cu128 and FlashAttention 2.8.3. Each wave-fifo burst uploaded the same 51,443 input IDs. These are medians of eight per-burst measurements.

| Condition | Request hits | Input tokens reused | Output tok/s | p50 TTFT ms | p99 TTFT ms | p99 gap ms | Peak allocated MiB | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cold off | 0% | 0% | 3,003 | 860 | 1,358 | 66 | 16,898 | 20,280 |
| Cold on | 99% | 73.90% | 3,668 | 753 | 832 | 73 | 15,925 | 20,282 |
| Primed off | 0% | 0% | 2,982 | 865 | 1,376 | 67 | 16,898 | 20,282 |
| Primed on | 100% | 74.65% | 3,711 | 814 | 872 | 79 | 16,164 | 20,282 |

Cold caching improved throughput by 22.1% and lowered median TTFT in all eight paired blocks. Primed caching improved median throughput by 24.5% and won six of eight paired throughput comparisons. The p99 inter-token gap grew under both conditions. Output lengths vary with batching and greedy EOS; throughput counts actual emitted IDs. One primed-on burst reached only 1,513 tok/s.

A retained snapshot occupied 42 MiB. Peak allocated memory nevertheless fell by 973 MiB cold and 733 MiB primed. Peak reserved memory changed by +2 MiB cold and 0 MiB primed. The GPU preflight restored 38,016 input tokens, matched 99/100 first-token IDs and measured a 0.125 maximum reference winner gap. It passed the predefined 0.5 tolerance. This comparison covers first-token decisions, not full-sequence equivalence.

[All client traces](results/rtx3090/wave-fifo/) and [GPU preflight](results/rtx3090/check.json). Recompute with `python experiments/prefix/run.py --report --blocks 8 --out experiments/prefix/results/rtx3090`.
