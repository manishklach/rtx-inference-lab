# Cross-request prefix caching

This experiment asks whether skipping repeated prefill pays for the GPU memory traffic needed to restore KV history. The cache is optional and local to one decoder instance, with a fixed model, tokenizer ID space and position origin. Four least-recently-used entries each hold an exact 384-token key and a private snapshot of all layers' prefix keys and values. Each hit copies a snapshot into the request's own dense KV slot. The engine computes the suffix at its absolute positions. Causal attention reads the retained prefix and new suffix using separate query and key sequence lengths.

A miss must finish prefill before another request can consume its entry. Admission ends the current batch when it encounters a duplicate pending prefix. This avoids duplicate work and can also reduce batch size. Prompts of 384 tokens or fewer take the normal path so at least one query produces first-token logits. The implementation matches the entire configured prefix. It does not search arbitrary shorter prefixes. Private slot copies simplify eviction and ownership. They also use bandwidth, and the packed attention path gathers full KV rows into temporary tensors. These costs make latency and peak memory empirical questions.

## Evidence available locally

The seed-0 workload contains 100 requests, 51,443 input IDs, a common 384-token prefix and distinct suffixes. A CPU test uses the production admission and projection paths, small randomly initialized Qwen3 weights, and PyTorch reference attention in place of FlashAttention. In a cold burst, one request populated the cache and 99 reused it. The engine counted 38,016 reused tokens (73.9% of input). Priming once with a separate suffix produced 100 hits and 38,400 reused input tokens. All 300 greedy IDs (three per request) matched cache-off in both conditions. The isolation test overwrites the producer slot, restores its original contents into another use of the slot, and checks LRU eviction. [Local tests](../../tests/test_prefix.py)

## Matched RTX 3090 comparison

Use the [v0.4.0 worker environment](../v04/README.md). Copy this release's rtx_benchmark.py, qwen_compact.py, qwen_kernels.py, prefix_cache.py, experiments/v03/burst_policy.py and experiments/v02/wire.py to /tmp on the worker. Also copy experiments/prefix/check_gpu.py to /tmp and run the GPU numerical preflight there:

    cd /tmp/final
    .venv/bin/python /tmp/check_gpu.py

Then run from the repository root on the client:

    python experiments/prefix/run.py --dry-run --blocks 1 --out results/prefix-plan
    python experiments/prefix/run.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 1 --out results/prefix-smoke
    python experiments/prefix/run.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 8 --out results/prefix
    python experiments/prefix/run.py --report --blocks 8 --out results/prefix

Each block runs cold/off, cold/on, primed/off and primed/on in balanced order, one fresh worker per burst. A disjoint seed-77 burst warms the engine. Cold starts with no retained prefix. Both primed conditions process the shared prefix plus a separate suffix before timing. Timed requests always upload every input ID. The default policy is wave-fifo. Repeat with --policy mix4096-upload for the other scheduler. Use a fresh output directory for each collection.

The report computes actual request hit rate, fraction of prompt tokens restored, end-to-end generated tok/s, median and p99 TTFT, p99 inter-token gap, generated count and peak allocated/reserved CUDA memory (MiB). Counters exclude warmups. The CUDA allocator peak resets immediately before serving and includes resident model, graphs, KV slots, retained prefixes and timed temporaries. It measures PyTorch allocator usage; driver-wide GPU usage can differ. Raw JSON also records retained snapshot bytes and evictions for cache-on. Results are per-policy medians across bursts. GPU correctness, peak memory and timing for this release await the funded run.
