# Innovation and research breakthroughs

The lab follows one question through five releases: what changes when success is measured at the remote client, all the way from prompt upload to receipt of the last token? Its contribution is the sequence of controlled experiments, decoder implementations, numerical checks and published client traces on a consumer RTX 3090. KV caching, continuous batching and CUDA graphs are established techniques. The evidence here supports claims about this implementation and these workloads.

| Experiment | What we learned | Evidence |
|---|---|---|
| Reference reproduction | Huang's final Qwen engine crossed 3,000 tok/s inside the pod, while the fastest remote-client run measured 2,566. Timing boundaries mattered before changing the model code. | [v0.1.0](https://github.com/manishklach/rtx-inference-lab/releases/tag/v0.1.0) |
| Find wasted decode capacity | The original dense Qwen decoder delivered 106 tok/s and used only 40.5% of allocated decode row slots to emit tokens. Immediate slot reuse, packed prefill and graph replay raised throughput to 1,157. Later compute and transport changes took the end-to-end median to 3,084 tok/s. | [Implementation, profiling and output-divergence audit](../experiments/v02/README.md) |
| Stream while admitting new prompts | At 3,102 tok/s, mixed admission cut median TTFT from 814 to 689 ms and p99 inter-token gap from 156 to 88 ms against same-session FIFO. Long prompts paid for that improvement: p99 TTFT rose from 1,301 to 1,369 ms. Single-upload timing alone could not explain the whole gain. | [v0.3 comparisons and traces](../experiments/v03/README.md) |
| Change who waits under burst load | A bounded initial prefill produced 3,064 tok/s and a 31 ms p99 gap. Its p99 TTFT beat FIFO in all six matched bursts. Median TTFT rose to 1,237 ms as first tokens arrived together. Four of six bursts met all three targets at once. | [v0.4 confirmation and worker profiles](../experiments/v04/README.md) |
| Separate reusable KV capacity from reusable prompt computation | A shared-prefix CPU test measured 99 cache hits and 38,016 prompt tokens skipped, with all 300 tested output IDs preserved on a small Qwen3 reference. The 3090 comparison now measures whether these saved projections offset KV copies and temporary memory. | [v0.5 cache experiment](../experiments/prefix/README.md) |

## What determines the value of a larger prefix cache?

We replayed 5,000 sequential requests per scenario with 4, 8 or 32 distinct prefixes and 4, 8, 16 or 32 LRU cache entries. Each capacity saw the same sequence within a traffic pattern. Every request contained a 384-token prefix and a unique 128-token suffix. A hit therefore restores three quarters of one request's input. Random trials used seed 2026.

With eight prefixes and four entries, fixed rotation evicted every prefix before reuse (0% hits, 0% token reuse, 4,996 evictions). Uniform random arrivals sometimes brought a prefix back soon enough (50.44%, 37.83%, 2,474). When two prefixes shared 80% of the selection probability, they returned frequently enough to raise the hit rate to 85.04%, reuse 63.78% of input tokens and reduce evictions to 744.

The 32-prefix runs show the marginal benefit of capacity:

| Traffic | Entries | Request hit rate | Input tokens reused | Evictions |
|---|---:|---:|---:|---:|
| Uniform random | 4 | 12.50% | 9.38% | 4,371 |
| Uniform random | 8 | 25.38% | 19.04% | 3,723 |
| Two hot prefixes | 4 | 78.54% | 58.91% | 1,069 |
| Two hot prefixes | 8 | 83.64% | 62.73% | 810 |
| Either pattern | 32 | 99.36% | 74.52% | 0 |

Doubling capacity from four to eight entries gained 9.66 percentage points of token reuse under uniform traffic and 3.82 points under skewed traffic. Four entries already captured much of the reuse from the two hot prefixes. At 32 entries, the only misses were the first request for each prefix. These CPU cache-component measurements use small KV tensors. Measuring the latency benefit and VRAM cost at each capacity requires a GPU run. [Full results](../experiments/prefix/cpu_sweep.csv) · [Sweep implementation](../experiments/prefix/cpu_sweep.py)

## Questions still open

How do the two lab policies compare with vLLM and SGLang on the exact same 3090 workload? Can Inkling 2 Mini benefit from speculative decoding on B300 or H200 at realistic concurrency? The comparison harness and Inkling recipe are ready for hardware validation. Neither experiment has produced a competitive GPU result yet. [Comparison protocol](../experiments/comparison/README.md)
