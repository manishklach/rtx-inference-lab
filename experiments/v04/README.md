# v0.4.0 burst tail latency on one RTX 3090

The opt-in `wave-fifo` policy delivered **3,064 output tok/s**, **1,237 ms p99 time to first token (TTFT)** and a **31 ms p99 inter-token gap**. This is the median result across six warm bursts. It beat FIFO on p99 TTFT in six of six matched blocks. Four bursts simultaneously beat matched FIFO, exceeded 3,000 tok/s and stayed at or below an 88 ms p99 gap.

| Policy | Output tok/s | Median TTFT | p99 TTFT | p99 gap |
|---|---:|---:|---:|---:|
| v0.2 FIFO | 3,000 | 930 ms | 1,335 ms | 169 ms |
| v0.3 shortest-first, mixed, single upload | 3,005 | 641 ms | 1,384 ms | 93 ms |
| v0.4 FIFO with a large initial prefill | **3,064** | **1,237 ms** | **1,237 ms** | **31 ms** |

All six candidate bursts generated 9,338 tokens. Five exceeded 3,000 tok/s and five met the 88 ms gap target. One delivered 2,988 tok/s and another had a 144 ms p99 gap. The historical v0.3 session measured 1,301 ms p99 TTFT for FIFO, 1,369 ms for mixed admission and 88 ms p99 gap for mixed admission. The v0.4 median also beat that historical FIFO time by 63 ms. The same-session control accounts for differences between machines and network conditions.

## Why the first-token tail grew

Shortest-first ordering moved long prompts to the back of the burst. In the archived v0.3 confirmation, the median prompt length among the last five requests to receive a token was 884 under mixed admission and 298 under FIFO (medians across six trials). Scheduling longest first moved short prompts to the back in the new sweep but did not consistently shorten the total time to serve the burst.

Three additional profiled bursts per policy timed each worker step and recorded the first generated token for each request. Worker TTFT starts when the first upload frame arrives. The client starts before serialization and stops each first-token timer on receipt.

| Median worker measurement | v0.2 FIFO | v0.3 mixed | v0.4 large first prefill |
|---|---:|---:|---:|
| Steps admitting prompts | 9 | 15 | 1 |
| Total time inside admission steps | 973 ms | 1,120 ms | 854 ms |
| Worker p99 TTFT | 1,064 ms | 1,116 ms | 944 ms |

The smaller v0.3 steps also advance active streams while the tail waits. The observed worker p99 increased by 52 ms. The median difference between client and worker p99 was 318 ms under both historical policies in this diagnostic session. These are separate distributions. Subtracting the admission totals alone would overstate the first-token penalty.

## How the candidate works

The server accepts the arriving requests in FIFO order. For the first step only, it can collect up to 65,536 prompt tokens or 100 requests, with a 100 ms coalescing deadline from first worker arrival. This workload contains 50,530 prompt tokens. If uploads arrive late, the engine starts with the available requests and switches to a 3,072-token admission budget. Client latency includes coalescing. The worker emits tokens as soon as the step produces them.

The prefill path writes prompt keys and values in one Triton kernel, fuses residual addition with RMS normalization, and runs the final layer's output projection and MLP only for rows that will emit tokens. It still computes and stores the KV history for every prompt position. CUDA decode graphs use batch-size buckets spaced by four. The comparison measures the whole configuration. Individual changes had different effects across the archived sweeps.

**The cost is typical first-token latency.** The six-run median p50 increased by 597 ms versus v0.3.0 (computed before rounding). Requests often receive their first tokens together and experience short gaps thereafter. A separately confirmed streaming policy, `short3584-fused`, achieved 3,009 tok/s and 666 ms median TTFT, but its p99 gap reached 145 ms. The large initial prefill is an option for simultaneous bursts. Paced traffic and production arrival distributions remain unmeasured.

## Workload and verification

One Runpod Community Cloud RTX 3090, 350 W power limit, driver 570.211.01, BF16 Qwen3-0.6B at snapshot `c1899de289a04d12100db370d81485cdf75e47ca`, Torch 2.8.0+cu128 and FlashAttention 2.8.3. The warm remote client sent the same 100 seed-0 requests over four SSH upload lanes and received every token through the standard SSH output stream. All six orderings of the three policies ran on one warm worker. Each table cell is the median of six per-burst statistics. Throughput counts generated IDs only. The p99 gap pools consecutive token receipts within requests in a burst. Profiling used a separate session.

On the full burst, the optimized and original projection paths matched 99 of 100 first-token IDs. The differing ID tied for the largest reference logit. Two subsequent teacher-forced steps matched 200 of 200 IDs on identical histories. This checks numerical behavior at those positions. The tests also reconstruct client throughput and latency percentiles directly from the per-request traces.

[Confirmation traces](results/wave-confirmation/) · [Worker profiles](results/diagnostic/) · [Streaming-policy confirmation](results/confirmation/) · [GPU check](check-burst.json) · [All screening runs](results/)

## Reproduce

Follow the [v0.3 setup](../v03/README.md) on a 24 GB RTX 3090. Copy the current qwen_compact.py, qwen_kernels.py, experiments/v02/wire.py and experiments/v03/burst_policy.py to /tmp on the worker alongside rtx_benchmark.py; the worker Python environment lives at /tmp/final/.venv. Run the following from the client repository root.

```sh
python experiments/v02/wire.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --lanes 4 --group 4 --bucket-step 8 --policies baseline,mix4096-upload,wave-fifo,mix4096-upload,wave-fifo,baseline,wave-fifo,baseline,mix4096-upload,wave-fifo,mix4096-upload,baseline,mix4096-upload,baseline,wave-fifo,baseline,wave-fifo,mix4096-upload --out results
python experiments/v04/analyze.py results
python -m unittest discover -s tests -q
```

Add `--profile-steps` for worker first-token timestamps and per-step timing. Run the uninstrumented command for the client confirmation.
