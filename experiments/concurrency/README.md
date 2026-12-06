# How single-user speed changes with concurrency

On one 24 GB RTX 3090 (310 W), one active stream decoded at 399 tok/s at the remote client and 405 tok/s at the worker. Including first-token waits and prompt delivery, the serial client workload delivered 153 tok/s. At 100 outstanding requests the client delivered 3,674 tok/s in aggregate and the median individual stream decoded at 106 tok/s after its first token.

![Aggregate throughput, median per-user decode speed, and worker/client gap percentiles by concurrency](scaling.png)

| Concurrency | Boundary | Aggregate tok/s | Pooled per-stream decode tok/s | Median user decode tok/s | Median user end-to-end tok/s | p95 gap ms | p99 gap ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | client | 153.31 | 399.414 | 406.943 | 144.652 | 5.369 | 11.5 |
| 1 | worker | 154.284 | 404.86 | 404.808 | 379.968 | 2.489 | 2.537 |
| 8 | client | 931.667 | 279.815 | 278.345 | 115.64 | 9.304 | 18.416 |
| 8 | worker | 965.541 | 283.46 | 285.395 | 256.199 | 3.562 | 15.914 |
| 16 | client | 1629.513 | 216.188 | 217.51 | 101.536 | 13.854 | 26.262 |
| 16 | worker | 1734.46 | 227.687 | 226.469 | 201.779 | 14.078 | 16.38 |
| 100 | client | 3673.796 | 108.152 | 106.21 | 48.136 | 13.65 | 226.51 |
| 100 | worker | 4317.801 | 111.737 | 97.303 | 72.733 | 11.2 | 16.329 |

Each cell is the median of four per-run statistics. All four blocks replayed the complete 100-request seed-0 shared-prefix fixture (51,443 input IDs) at each load. Trial order rotated so each load occupied every position once. The v0.7 wave-prefix policy used BF16 Qwen3-0.6B, greedy EOS, a separate priming request, four prefix-aware upload lanes, and a raw PTY return channel. Each fresh worker restored 38,400 input tokens in its timed run. Every trace passed output, admission-limit, cache and timestamp checks. Actual generated lengths vary with batching and EOS.

## How to interpret the metrics

- Concurrency is the maximum number of requests the remote client has offered and has not yet seen finish. At 1, the next request starts after the previous final token reaches the client. At 8 and 16, returned completions release slots, and the client refills them until it exhausts the same 100 prompts. At 100 all prompts arrive as one burst. The queue source is finite, so active streams drain toward the end.
- Aggregate throughput divides every generated ID by elapsed time on the corresponding clock. The worker clock starts when the first upload frame arrives and ends at its final emission. This period includes idle time waiting for the remote client to refill slots, especially at concurrency 1.
- Pooled per-stream decode divides the number of within-request token transitions by the sum of their durations. At concurrency 1 this is single-stream decode speed, excluding time to first token. At higher concurrency these intervals overlap across users.
- Median user decode is the median of each request's (output count minus one) divided by its first-to-last token span. One-token responses have no decode interval. Median user end-to-end includes the first-token wait and uses all generated tokens divided by that request's total lifetime.
- Each gap percentile pools successive timestamps within individual requests at the named boundary. Worker samples timestamp output frames before writing. Client samples timestamp complete frame receipts. All tokens within one frame share a timestamp. Cross-host clock synchronization is unnecessary.

At 100 outstanding the worker p99 gap measured 16 ms while the client p99 reached 227 ms. The earlier v0.7 confirmation on a separate 350 W worker recorded 3,846 client tok/s and a 34 ms median p99 gap. This rerun sustains high throughput but shows substantial remote delivery variation. Neither result measures Perence's model, GPU, or sampling setup. [Earlier confirmation](../v07/README.md)

## Reproduce

Use the [deployment guide](../../docs/deploy.md) to provision the worker, copy the files, and run this checkout. Recompute the saved values locally:

    python experiments/concurrency/run.py --report --out experiments/concurrency/results
    python experiments/concurrency/plot.py

The graph requires Matplotlib. [All sixteen dual-boundary traces](results/) · [Runtime environment](environment/runtime.txt)
