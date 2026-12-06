# RTX inference lab

## Run the lab

Install from this checkout with `python -m pip install .`, then run `rtx-lab replay` on CPU. It recomputes the v0.11 result from the token traces bundled in the wheel, including all four output checks and latency gates. On a prepared RTX 3090, `rtx-lab reproduce-gpu --output runs/v011` starts a local HTTP server, measures fresh paired requests and saves the same metrics. [GPU setup, OpenAI-compatible chat serving and remote benchmarking](docs/replay-and-serve.md)

Fresh remote HTTP trials on a 3090 reached **638.3 final-1K tok/s** on the v0.11 answer with all four pairs exact. Across 32 more application-prompt pairs, all 64 responses matched the corresponding release outputs. On 32 distinct public software issues, the scalar server matched an independent BF16 Transformers decoder on **4/32** complete answers. [Remote measurements, correctness disagreements, energy and cost](experiments/http/README.md)


[Deploy on RTX 3090 or AMD MI300X: setup, smoke test, benchmarks and teardown](docs/deploy.md)

How fast can one 24 GB RTX 3090 serve 100 simultaneous Qwen3-0.6B requests, and what does that speed feel like to someone waiting for tokens? This lab follows the path from a dense PyTorch decoder at **106 output tok/s** to a streaming engine above **3,000 output tok/s**. The client records when each token arrives, so a run can improve aggregate throughput while making individual streams less smooth.


| Question | What the RTX 3090 runs showed |
|---|---|
| Where did the first big gain come from? | Only 40.5% of dense decode slots emitted a token. Immediate slot reuse, packed prefill and CUDA graphs together took the client from 106 to 1,157 tok/s. |
| Which scheduler serves short prompts sooner? | Shortest-first admission with one upload per admission step reached 3,102 tok/s and a 689 ms median first-token wait. In that experiment its p99 wait rose to 1,369 ms. |
| Which scheduler smooths streaming? | A large initial prefill reached 3,064 tok/s with a 31 ms p99 gap. It beat the matched FIFO p99 first-token wait at the cost of a longer median wait. |
| What if requests share a long prompt? | With a 384-token shared prefix, cold caching reused 73.9% of all input tokens and raised throughput from 3,003 to 3,668 tok/s. |

The scheduling experiments use a 50,530-input-token burst. The cache experiment uses 51,443 input tokens with a common prefix. Compare policies against the control in their own experiment. In eight matched cache-off bursts per engine, shortest-first reached 3,279 output tok/s, large initial prefill 3,254, vLLM 2,883 and SGLang 2,358. vLLM had the shortest p99 inter-token gap at 79 ms. [Four-way measurements and traces](experiments/comparison/README.md)

## How a request moves through the engine

```mermaid
flowchart LR
    A[Remote client submits prompt] --> B[Worker admission queue]
    B --> C[Scheduler selects prompts and live streams]
    C --> D[Prefill prompt and populate KV slots]
    D --> E[GPU decodes next tokens]
    E -->|Unfinished requests| C
    E --> F[Worker emits token events]
    F --> G[Remote client receives tokens]
```

Time to first token starts at client submission and ends at the first receipt. The p99 inter-token gap measures pauses between receipts within a request. A worker timestamp at emission lets us investigate whether a pause was already visible before delivery.

| Follow the experiments | What the graph measures |
|---|---|
| [How a 100-request burst crossed 3,000 tok/s](docs/blog/from-106-to-3000.md) | Aggregate generated tokens received per second while many users share the GPU |
| [What happens during one 8K answer](docs/blog/one-long-answer.md) | Decode rate as the KV history grows, with client TTFT, token gaps and output checks |
| [Research record across releases](docs/innovation-research-breakthroughs.md) | Implementations, matched controls, numerical checks and hardware-specific results |

The warm-burst graph shows why throughput alone was insufficient. Each point represents one timed burst. A run could exceed 3,500 tok/s and still miss the first-token deadline.

![Warm RTX 3090 bursts showing throughput, token gaps and both first-token latency percentiles](experiments/v10/warm-delivery.png)

## Does suffix verification generalize?

The v0.12 experiment compares the scalar and suffix decoders on new code and prose prompts. It checks all generated IDs and the decoded text, measures how repetitive the actual output was, and scores client throughput and both latency gates in each matched pair. Natural answers, fixed-length continuations, and earlier activation have separate results. [RTX 3090 paired trials and traces](experiments/v12/README.md)

## Qwen at 8K on RTX 3090

On one RTX 3090, Qwen3-0.6B delivered **646.4 client tok/s over the final 1,000 tokens** of the 8,192-token code answer, up from 242.0 with the original decoder. All four candidate runs exceeded 300 tok/s and matched every reference token ID and the decoded text.

Across four matched pairs, whole-answer throughput rose from 281.1 to 319.2 tok/s. Median client time to first token (TTFT) rose from 411.2 to 433.8 ms, while the median of the per-answer p99 inter-token gaps fell from 30.1 to 22.3 ms. **One of four pairs** improved throughput and kept both client latency measures at or below its control.

After 6,800 output tokens, the worker can verify a repeated continuation in one Qwen pass. The decision below is made again as the answer grows.

```mermaid
flowchart TD
    A[Look up the last five tokens in this answer] --> B{Earlier matching suffix?}
    B -->|No usable continuation| C[Run one ordinary decode step]
    B -->|Yes| D[Propose up to three following IDs]
    D --> E[Qwen evaluates all proposed positions causally]
    E --> F[Emit matching prefix and next Qwen prediction]
    C --> G[Advance the committed KV position]
    F --> G
```

![Final-1K speed, first-token latency and p99 gap for each matched Qwen pair](experiments/v11/paired-client.png)

![GPU timings by cache position and final-1K rates for individual Qwen and Inkling runs](experiments/v11/late-decode.png)

[Decoder profile, Inkling sampling comparison and all 18 traces](experiments/v11/README.md)

## Single-stream long answers

On one RTX 3090, Qwen3-0.6B delivered **285–318 end-to-end tok/s** for a single request. Inkling 2 Mini delivered **104–106 tok/s** and produced a longer article. Both engines received the same three prompts twice with an 8,192-token cap. The client measured time from submission to the last answer token, including the wait for the first token.

![Single-stream decode speed per 1,000 output tokens](experiments/long_answers/decode-by-segment.png)

![Remote client TTFT and p99 inter-token gap](experiments/long_answers/client-latency.png)

[Per-prompt results, answer checks and traces](experiments/long_answers/README.md)

## v0.10.0 experiment · Profiling the remaining warm misses

Indexed KV reads during prefill and extra copies of computed return frames delivered **3,679 output tok/s** and a **36.9 ms client p99 gap** across twelve warm bursts on one RTX 3090. Median and p99 TTFT were **639 and 702 ms**. Four bursts met every target, compared with two for the same-pod v0.9 control. [Seven-miss profile, paired graphs, correctness check and raw traces](experiments/v10/README.md)

## v0.9.0 · Warm connections and late uploads

On one RTX 3090, six remote connection sets carried three primed bursts each. Reuse delivered **3,676 tok/s** and a **40 ms p99 inter-token gap** across bursts, with **644 ms median TTFT** and **683 ms p99 TTFT**. These are medians of per-burst measurements. **Two of twelve** reused bursts and **zero of six** fresh bursts met all four targets simultaneously. [Per-burst graph, profiles of the two v0.8 misses, and reproduction steps](experiments/v09/README.md)

![Throughput, median and p99 TTFT, and p99 token gap for each fresh connection set and its two reused bursts](experiments/v09/warm-connections.png)

Sending each prompt group on two upload lanes brought all 100 prompts into a 21 ms worker window in every warm burst. All twelve exceeded 3,500 tok/s. Five also met the gap and both TTFT targets, matching the control's five joint passes. [Late-upload experiment, graphs and timing boundaries](experiments/upload/README.md)

In the separate paired upload study, redundant copies cost twice the prompt bytes and cut the worst worker arrival spread from **1,338 to 20.6 ms**. Seven redundant bursts met both first-token limits and eight met the streaming gap limit. Only five did both. The worker window starts at receipt of the first group; measured from remote submission, eleven redundant bursts exceeded 100 ms and one was unresolved.

![Twelve warm bursts per upload method, showing arrival spread, output throughput, p99 gap and p99 TTFT](experiments/upload/upload-delivery.png)

## v0.8.0 · Where does the stream pause?

On the same RTX 3090, the remote SSH client saw a **193 ms** p99 inter-token gap while the worker emitted tokens **13 ms** apart at p99. Four paired bursts tested a new prompt upload format and a striped TLS return. The remote client gap fell to **46 ms**, throughput moved from **3,728 to 3,655 tok/s**, and median time to first token (TTFT) fell from **739 to 700 ms**. These are medians across bursts.

![Remote SSH, remote striped TLS and on-pod SSH compared on throughput, median TTFT and p99 inter-token gap](docs/v08-placement.png)

**Two of four remote striped bursts** cleared 3,500 tok/s and stayed below 54 ms p99 gap in the same run. None also matched the earlier 635 ms TTFT. With the client on the pod using ordinary SSH, **six of six** cleared all three targets, with a median of **4,481 tok/s**, **286 ms TTFT** and a **13 ms p99 gap**. That measurement ends at the on-pod receiver. [Per-burst graph and interpretation](docs/innovation-research-breakthroughs.md#v080--where-the-delivery-delay-accumulated) · [Traces and reproduction](experiments/v08/README.md)

## v0.7.0 · What reaches the client?

**RTX 3090 burst.** Sending the 384-token prefix by reference cut upload traffic from 116,480 to 43,925 bytes. With a raw SSH terminal (PTY) return, the primed decoder delivered **3,846 output tok/s**, **635 ms median and p99 time to first token**, and a **34 ms p99 token gap**. The same-pod cache-on control measured 3,696 tok/s and a 69 ms gap. Five of six candidate bursts beat the historical 54 ms vLLM gap. [RTX confirmation and profiles](experiments/v07/README.md)

![RTX throughput and p99 token gap for each of six bursts per condition](docs/rtx-v07-confirmation.png)

**AMD MI300X.** On vLLM, prefix uploads with PTY return raised client throughput from 6,067 to **6,579 tok/s** versus literal uploads with pipe return. The median p99 gap fell from 65 to **48 ms**. Literal uploads with PTY had the longest median gap, so the choice of return channel depended on the upload format. [MI300X worker and client measurements](experiments/mi300x/README.md)

![MI300X throughput and p99 token gap by upload codec and SSH return channel](docs/mi300x-transport.png)

**One reader versus a full burst.** On a separate 310 W RTX 3090, one stream decoded at **399 tok/s** at the client, or **153 tok/s** including first-token waits. At 100 outstanding requests the client received **3,674 tok/s** in aggregate. Its p99 gap reached **227 ms** while the worker p99 was **16 ms**. The 34 ms confirmation result describes one session. [Concurrency sweep and metric definitions](experiments/concurrency/README.md)

![Throughput, median user decode speed and worker and client gaps at concurrency 1, 8, 16 and 100](experiments/concurrency/scaling.png)

## v0.6.0 · Four engines serving the same shared prefix

A burst of 100 requests shared its first 384 input tokens. We ran both lab policies, vLLM 0.11.0 and SGLang 0.5.6 on one 310 W RTX 3090. Each bar is the median of eight bursts. Time to first token (TTFT) includes the wait from simultaneous arrival. The inter-token gap measures the wait between successive token receipts within a request.

**Cold prefix.** The engine was warm and the prefix cache started empty. Shortest-first gained 705 output tok/s with caching and cut p99 TTFT from 1,417 to 845 ms. Large initial prefill shortened the p99 gap from 107 to 80 ms. vLLM served first tokens sooner with caching, but its p99 gap grew from 65 to 82 ms.

![Cold prefix, cache off and on for all four engines across throughput, median and p99 TTFT, and p99 inter-token gap](docs/four-engine-cold.png)

**Primed prefix.** One separate request introduced the prefix before timing. With caching enabled, all four engines hit on every request and reused 74.65% of input tokens. Large initial prefill led throughput at 3,556 tok/s and median TTFT at 656 ms. vLLM had the shortest p99 gap at 54 ms. SGLang had the shortest p99 TTFT at 839 ms.

![Primed prefix, cache off and on for all four engines across throughput and client latency](docs/four-engine-warm.png)

[All 16 conditions, peak VRAM and 128 traces](experiments/comparison/results/rtx3090-shared/README.md) · [Research findings](docs/innovation-research-breakthroughs.md#four-engines-with-the-same-prefix) · [Regenerate both figures](docs/plot_four_engines.py)

## Reading the prefix-cache traces

![Four paired plots of throughput, median and p99 time to first token, and p99 inter-token gap for cache off and on, cold and primed](docs/cache-bursts.png)

Each line joins two bursts in the same block. **Cold** starts with an empty prefix cache on a warmed engine. **Primed** processes a separate request with the common prefix before the timer starts. Higher throughput and shorter waits are better. The low primed-on point is a real 1,513 tok/s burst included in the eight-run median of 3,711 tok/s.

The cold-cache p99 first-token wait fell from **1,358 to 832 ms**, while the p99 gap between successive tokens rose from **66 to 73 ms**. The retained prefix took 42 MiB. Cold peak allocated memory fell by 973 MiB across the whole workload, while peak reserved memory rose by 2 MiB. [Measurements and memory definitions](experiments/prefix/README.md) Â· [All 32 traces](experiments/prefix/results/rtx3090/wave-fifo/) Â· [Regenerate the plots](docs/plot_cache_bursts.py)

## v0.5.0 cross-request prefix caching

The decoder can now retain a 384-token prefix across requests. On the shared-prefix CPU fixture, 99 of 100 requests hit the cache and the engine skipped prefill for 38,016 of 51,443 input tokens (73.9%). All 300 generated IDs (three per request) matched the uncached small Qwen3 reference, both cold and primed. A matched RTX 3090 harness records hit rates, client throughput and latency, and peak allocated and reserved GPU memory. On the RTX 3090 the cold-cache median reached 3,668 output tok/s versus 3,003 cache-off, and p99 TTFT fell from 1,358 to 832 ms. [Cache experiment](experiments/prefix/README.md)

### How often does a prefix return before eviction?

Each of 36 CPU scenarios replayed 5,000 sequential requests from a cold cache. With eight distinct prefixes, changing the request order or cache capacity produced these results:

| Traffic across eight prefixes | Cache entries | Request hit rate | Input tokens reused | Evictions |
|---|---:|---:|---:|---:|
| Fixed rotation | 4 | 0.00% | 0.00% | 4,996 |
| Uniform random | 4 | 50.44% | 37.83% | 2,474 |
| Two prefixes share 80% of selection probability | 4 | 85.04% | 63.78% | 744 |
| Fixed rotation | 8 | 99.84% | 74.88% | 0 |

In fixed rotation, seven other prefixes arrive before the first one returns. Four entries evict it too soon. Eight entries retain every prefix after its first miss. Each hit reuses 384 of 512 input tokens, giving a 75% token-reuse ceiling. [All 36 results](experiments/prefix/cpu_sweep.csv) Â· [Reproduce the sweep](experiments/prefix/cpu_sweep.py)

[Innovation and research breakthroughs](docs/innovation-research-breakthroughs.md) Â· [Four-way engine comparison and Inkling experiment](experiments/comparison/README.md)

## v0.4.0 burst scheduling

On one Runpod RTX 3090, the BF16 Qwen3-0.6B decoder delivered **3,064 generated tokens/s end to end** with a **31 ms p99 inter-token gap**. Its p99 time to first token (TTFT) beat FIFO in all six matched bursts.

| Policy | Output tok/s | Median TTFT | p99 TTFT | p99 inter-token gap |
|---|---:|---:|---:|---:|
| FIFO control | 3,000 | 930 ms | 1,335 ms | 169 ms |
| v0.3.0 shortest-first mixed scheduling | 3,005 | 641 ms | 1,384 ms | 93 ms |
| v0.4.0 large initial prefill | **3,064** | **1,237 ms** | **1,237 ms** | **31 ms** |

**Why the median rose while p99 fell.** The new policy gives incoming requests up to 100 ms to form a large initial batch. Short prompts that previously started streaming early now wait for more of the burst. Long prompts that previously waited through several admission steps can receive their first token in the same batch. That brought the middle and the tail of the first-token distribution together. Once prefill finished, the GPU could keep decoding with fewer interruptions.

Each figure is the median of six per-burst client measurements on the same warm worker. Four of six bursts exceeded 3,000 output tok/s, beat their matched FIFO p99 TTFT, and kept the p99 gap at or below 88 ms in the same run. [Experiment report](experiments/v04/README.md) Â· [Confirmation traces](experiments/v04/results/wave-confirmation/)

## v0.3.0 burst scheduling

The BF16 Qwen3-0.6B decoder reached **3,102 generated tok/s end to end** on one RTX 3090. All six single-upload bursts exceeded 3,000 tok/s. Compared with FIFO on the same worker, median time to first token (TTFT) fell from **814 to 689 ms**, and the p99 gap between consecutive tokens fell from **156 to 88 ms**. The p99 first-token wait increased from **1,301 to 1,369 ms**.

| Burst policy | Output tok/s | Median TTFT | p99 TTFT | p99 inter-token gap |
|---|---:|---:|---:|---:|
| v0.2 FIFO control | 3,098 | 814 ms | 1,301 ms | 156 ms |
| Mixed, 4,096-token budget | 3,076 | 696 ms | 1,374 ms | 87 ms |
| Mixed, 4,096-token budget, single upload | **3,102** | **689 ms** | **1,369 ms** | **88 ms** |

Each burst submitted the same 100 requests (50,530 input tokens). The remote client timed prompt serialization through receipt of the final generated token. Each cell is the median of six per-burst statistics, with all six policy orderings represented on one warm GPU.

The mixed scheduler sends shorter prompts first and lets active streams decode while it admits new prompts. The single-upload variant combines token IDs, slot indices, positions and prompt offsets in one host-to-GPU transfer per admission step. Four persistent network upload connections still carry the burst. [Experiment report and reproduction instructions](experiments/v03/README.md) Â· [Raw client traces](experiments/v03/results/upload-confirmation/)

How much throughput reaches a user on one RTX 3090, and how long do they wait between tokens? This repository follows two experiments: a DistilGPT2 decoder built with PyTorch primitives, then a BF16 Qwen3-0.6B port compared with Eason Huangâ€™s KV-cache baseline and compiled final engine. The raw client traces include every generated token ID and receipt timestamp.

## How v0.2.0 reached 3,000 tok/s

The dense decoder spent 61 seconds in decode and 5 seconds in prefill. A finished request kept its row until the longest request in its batch finished. Only **9,097 of 22,460 decode row slots (40.5%)** emitted a token. That observation led us to change the scheduler first.

| Configuration on the same RTX 3090 | Client burst output tok/s | Paced median TTFT | Paced p99 TTFT | Paced p99 inter-token gap |
|---|---:|---:|---:|---:|
| Original dense decoder | 106 | 3,386 ms | 10,462 ms | 131 ms |
| Immediate KV-slot reuse, packed prefill, CUDA graph decode | 1,157 | 407 ms | 943 ms | 35.7 ms |
| Fused kernels, 100 slots, larger prefill budget | 1,849 | 477 ms | 1,370 ms | 39.3 ms |
| Finer graph sizes and four binary upload connections | **3,084** | **477 ms** | **1,631 ms** | **36.7 ms** |

**Inside the decoder**, immediate slot reuse let waiting requests start sooner. Packing prompts avoided padding shorter inputs to the longest prompt. CUDA graphs reduced repeated launch overhead. Triton kernels fused normalization, rotary embedding operations and activation work. The final configuration added graph sizes every eight rows to reduce padded decode work.

**Between the client and GPU**, four persistent SSH connections uploaded losslessly compressed groups of four prompts to one engine. One stream returned every generated token ID. The client timer started before prompt serialization and stopped at the last token received. Model loading, graph capture, connection setup and text tokenization were outside the timer.

**The latency trade-off depended on load.** Burst submitted all 100 requests together. Across the ten final bursts, the median of the trial p50 TTFTs was 911 ms and the median of the trial p99 inter-token gaps was 155 ms. The tableâ€™s latency columns come from separate 100-request Poisson replays at 1.8 requests/s. Immediate slot reuse produced the largest observed TTFT improvement. Later changes raised peak throughput while paced p99 TTFT grew from 943 to 1,631 ms. Each intermediate burst and each paced configuration was measured once. Several changes landed together, so these gains apply to whole configurations.

The [experiment report](experiments/v02/README.md) includes the [confirmation traces](experiments/v02/results/confirmation), reproduction commands, GPU checks and the [29-prompt output-divergence audit](experiments/v02/decisions.csv).

## v0.1.0 Qwen3 reference comparison

**Huangâ€™s final engine crossed 3,000 generated tokens/s inside the pod. The fastest remote-client run reached 2,566 tokens/s.** All three engines ran on the same 24 GB RTX 3090 in Runpod EU-CZ-1.

| Engine | On-pod burst, tok/s | Streaming client burst, tok/s | Paced median TTFT | Paced p99 TTFT | Paced p99 inter-token gap |
|---|---:|---:|---:|---:|---:|
| Huang KV-cache baseline | 88 | 87 | 18.95 s | 39.75 s | 205 ms |
| Our dense static-batch decoder | 302 | 279 | 3.90 s | 8.04 s | 149 ms |
| Huang final | 3,451 | 2,055 | 450 ms | 942 ms | 25.5 ms |

![Peak token throughput inside the pod and at the client](docs/throughput.png)

The burst test offered 100 requests together. The paced test used Poisson arrivals at 1.8 requests/s. Both used seed 0, 50,530 input tokens, variable prompt and generation lengths, and EOS stopping. Each cell comes from one warmed replay. Client timings include serialization, SSH transport and delivery of generated token IDs. The timer starts after model and connection setup. The on-pod and client numbers are separate runs.

![First-token and inter-token latency under paced arrivals](docs/latency.png)

On the final engine, sending compressed input IDs in groups of eight let processing start before the entire burst arrived. Three client runs reached **2,479, 2,566 and 2,558 tok/s**. Their burst p99 token gaps ranged from 52 to 186 ms. At the paced load, the final engine's on-pod p99 token gap was 3.4 ms. Client-side event coalescing makes the receipt distribution different from the decoder step distribution.

### Benchmark architecture

```mermaid
flowchart LR
  T[Seeded prompt and arrival trace] --> C[Client timer and sender]
  C -->|Token IDs over persistent SSH| Q[Runpod request queue]
  Q --> E[Selected Qwen3 engine]
  E --> G[RTX 3090 prefill and decode]
  G -->|Token ID and request ID| S[Stream writer]
  S -->|SSH| R[Client receipt timestamps]
  R --> M[Output tok/s, TTFT and inter-token gaps]
```

### The original v0.1 dense decoder

```mermaid
flowchart LR
  A[Queued requests] --> B[Static batch with left padding]
  B --> P[Prefill with Qwen3 weights and rotary embeddings]
  P --> K[Contiguous per-layer KV cache]
  K --> D[One-token attention and MLP]
  D --> O[Greedy token and EOS check]
  O -->|Unfinished batch| K
  O -->|Token event| C[Client]
```

Our decoder retains batch slots until the batch finishes. Huangâ€™s final engine combines paged allocation, continuous batching, CUDA graphs, scheduling overlap and compilation. These measurements compare the complete engines; they do not isolate the contribution of each individual optimization.

**Correctness remains open.** On the burst trace, our decoder and Huangâ€™s final engine produced identical full outputs for 71/100 prompts. In a separate Hugging Face BF16 teacher-forced check of up to eight positions per response, our decoder matched 642/656 predictions. Throughput counts the actual output lengths of each run. [Check results](qwen-check.json)

## DistilGPT2 milestone

The fixed workload used 64 requests, 32 input tokens and 32 generated tokens each. The baseline recomputed each prefix. Adding a KV cache at batch one changed throughput from 334 to 320 tok/s. Increasing the cached batch to 32 reached 9,283 tok/s, and batch 64 reached **19,721 tok/s**. A separate warm Runpod Serverless client test returned all 2,048 IDs at **1,838 tok/s** at batch 64. Five of 64 greedy continuations differed from the baseline. Model, workload and transport differ from the Qwen experiment. [Engine timings](rtx3090-engine.json) Â· [Serverless round trips](rtx3090-roundtrip.json) Â· [CPU smoke run](cpu-results.jsonl)

## Run and verify

Clone with `git clone https://github.com/manishklach/rtx-inference-lab.git`. The local benchmark module implements Eason Huang's seeded workload, arrival schedule and metric definitions. Compatibility was checked against [Huang's pinned reference](https://github.com/GuyOnWifi/scheduler/tree/94621b348442bbf46ed738a544de6bb1a280d1e2) and 256 archived burst and paced summaries. Installation details, engine tags, model revisions, worker layout, and replay commands are in the [reproduction guide](docs/reproduce.md).

```bash
python -m unittest discover -s tests -p test_traces.py -v
# Model test requires PyTorch and transformers==4.57.6. It uses local random weights.
python -m unittest discover -s tests -v
# Figure generation requires matplotlib.
python docs/plot_results.py
```

| Files | Contents |
|---|---|
| [bench.py](bench.py), [worker.py](worker.py) | DistilGPT2 decoder, benchmark loop and Serverless handler |
| [qwen_dense.py](qwen_dense.py) | Our Qwen3 forward pass, contiguous cache and static scheduler |
| [qwen_client.py](qwen_client.py), [qwen_stream.py](qwen_stream.py) | Arrival replay, live token delivery and client timing |
| [qwen_native.py](qwen_native.py), [qwen_check.py](qwen_check.py) | In-process controls and independent reference check |
| `qwen-{base,ours,final}-{burst,paced}.json` | Per-request outputs, receipt times and summaries |
| `qwen-*-worker-*.json`, `qwen-final-pipeline-*.json` | On-pod controls and three transport trials |

Huang authored the two tagged reference engines and benchmark dataset/metrics. Our contributions are the dense decoder port, client transport and timing harness, and these RTX 3090 measurements. [Upstream repository](https://github.com/GuyOnWifi/scheduler) Â· [Huangâ€™s write-up](https://easonhuang.dev/blog/llm_inference_engine)

## License

Original project code and documentation are available under the [MIT License](LICENSE). Third-party software and model weights retain their respective licenses.
