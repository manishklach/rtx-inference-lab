# Innovation and research breakthroughs

The lab follows one question across releases: what changes when success is measured at the remote client, all the way from prompt upload to receipt of the last token? Its contribution is the sequence of controlled experiments, decoder implementations, numerical checks and published client traces on a consumer RTX 3090. KV caching, continuous batching and CUDA graphs are established techniques. The evidence here supports claims about this implementation and these workloads.

## Release record and measurement boundaries

Three experiments use different clocks or denominators. The DistilGPT2 prototype measured fixed-size batches. The Qwen burst tests counted all generated tokens received across 100 requests. The long-answer tests timed one stream, down to the final 1,000 tokens. The following record gives each result its own workload and control.

| Milestone | Achievement and trade-off |
|---|---|
| DistilGPT2 prototype | On 64 short requests, batch-one KV caching changed 334 to 320 engine tok/s. A cached batch of 64 reached 19,721 engine tok/s. A separate warm Serverless round trip returned 2,048 IDs at 1,838 tok/s. Five continuations differed from the baseline. [Engine timings](../rtx3090-engine.json) · [Round trips](../rtx3090-roundtrip.json) |
| v0.1–v0.2 · Reference, correctness and throughput | Reproduced Eason Huang's workload and compared worker and client clocks. Packed prefill and early slot reuse lifted the dense decoder from 106 to 1,157 tok/s. Fused kernels and larger prefills reached 1,849. Finer CUDA graphs and four binary upload connections reached a median 3,084 over ten bursts. Replaying the first divergent position reproduced 29/29 dense choices. FP32 preferred the dense token 15 times and Huang's 14 times. Thirteen dense BF16 decisions had tied maximum logits. [Profiles and decision audit](../experiments/v02/README.md) |
| v0.3–v0.4 · Admission policy | A 4,096-token prefill budget and shortest-first admission reached 3,102 tok/s with 689 ms median TTFT. Large initial prefill later reached 3,064 tok/s with 31 ms p99 gap. It beat FIFO's p99 TTFT in all six matched bursts while raising median TTFT to 1,237 ms. [Mixed admission](../experiments/v03/README.md) · [Bounded initial prefill](../experiments/v04/README.md) |
| v0.5–v0.5.1 · Prefix caching and reproducibility | Implemented cross-request KV snapshots and made the seeded benchmark harness self-contained. The CPU sweep varied prefix count, repetition pattern and cache capacity over 36 configurations of 5,000 requests. On the 3090 a retained snapshot occupied 42 MiB, yet primed peak allocated memory fell 733 MiB and peak reserved memory held steady in the reported comparison. [Cache sweep, GPU traces and correctness limits](../experiments/prefix/README.md) · [Harness verification](https://github.com/manishklach/rtx-inference-lab/releases/tag/v0.5.1) |
| v0.6 · Engine comparison | With the 384-token prefix primed, all four engines hit on every request and reused 74.65% of input tokens. Large initial prefill reached 3,556 tok/s and 656 ms median TTFT. vLLM had the shortest p99 gap at 54 ms. SGLang had the shortest p99 TTFT at 839 ms. [Four-engine comparison](../experiments/comparison/README.md) |
| v0.7 · Concurrency and transport | Traced worker and client at concurrency 1, 8, 16 and 100 on the 3090. On MI300X with vLLM, changing literal uploads and pipe return to prefix uploads and PTY return moved client throughput from 6,067 to 6,579 tok/s and p99 gap from 65 to 48 ms. [Concurrency traces](../experiments/concurrency/README.md) · [AMD transport trial](../experiments/mi300x/README.md) |
| v0.8–v0.9 · Remote delivery | Moving the receiver onto the pod brought worker and client p99 gaps to about 13 ms. Two of four remote striped trials cleared both throughput and gap targets. Redundant prompt uploads then reduced the worst worker arrival spread from 1,338 to 20.6 ms at twice the prompt bytes. Five of twelve warm bursts met all four client targets. [Placement](../experiments/v08/README.md) · [Upload traces](../experiments/upload/README.md) |
| v0.10 · Investigating the seven warm misses | Indexed prefill saved a median paired 16.1 ms on the worker with matching first-token IDs. With added return-frame copies, client p99 gap fell from 58.0 to 36.9 ms at 3,679 tok/s. Four of twelve bursts met all targets versus two same-pod controls. Separate single-stream runs measured whole-answer Qwen at 285–318 tok/s and quantized Inkling at 104–106 on identical prompts. [Paired profiles](../experiments/v10/README.md) · [Long-answer results](../experiments/long_answers/README.md) |
| v0.11 · Late decode and output preservation | Qwen's four-position verifier raised final-1K throughput from 242.0 to 646.4 tok/s on the repetitive code answer. All four candidates matched every reference ID. Only one pair met both latency conditions as well. On Inkling prose, backend sampling delivered 102.5 versus 98.5 final-1K tok/s, with a longer client p99 gap. [Paired trials and raw outputs](../experiments/v11/README.md) |

## How the early decoder changed

| Experiment | What we learned | Evidence |
|---|---|---|
| Reference reproduction | Huang's final Qwen engine crossed 3,000 tok/s inside the pod, while the fastest remote-client run measured 2,566. Timing boundaries mattered before changing the model code. | [v0.1.0](https://github.com/manishklach/rtx-inference-lab/releases/tag/v0.1.0) |
| Find wasted decode capacity | The original dense Qwen decoder delivered 106 tok/s and used only 40.5% of allocated decode row slots to emit tokens. Immediate slot reuse, packed prefill and graph replay raised throughput to 1,157. Later compute and transport changes took the end-to-end median to 3,084 tok/s. | [Implementation, profiling and output-divergence audit](../experiments/v02/README.md) |
| Stream while admitting new prompts | At 3,102 tok/s, mixed admission cut median TTFT from 814 to 689 ms and p99 inter-token gap from 156 to 88 ms against same-session FIFO. Long prompts paid for that improvement: p99 TTFT rose from 1,301 to 1,369 ms. Single-upload timing alone could not explain the whole gain. | [v0.3 comparisons and traces](../experiments/v03/README.md) |
| Change who waits under burst load | A bounded initial prefill produced 3,064 tok/s and a 31 ms p99 gap. Its p99 TTFT beat FIFO in all six matched bursts. Median TTFT rose to 1,237 ms as first tokens arrived together. Four of six bursts met all three targets at once. | [v0.4 confirmation and worker profiles](../experiments/v04/README.md) |
| Separate reusable KV capacity from reusable prompt computation | A shared-prefix CPU test measured 99 cache hits and 38,016 prompt tokens skipped, with all 300 tested output IDs preserved on a small Qwen3 reference. The subsequent 3090 trials measured peak allocated and reserved memory alongside latency and throughput. | [v0.5 cache experiment](../experiments/prefix/README.md) |

## Where streaming time goes on RTX and AMD

A GPU can emit tokens steadily while a remote reader sees pauses. To locate the delay, v0.7.0 matches worker emission and client receipt intervals for the same token pairs. Each boundary uses its own clock. [Deploy and reproduce both GPU paths](deploy.md)

### RTX 3090: prompt arrival and return delivery

With literal uploads, later prompts interrupted decode. In four balanced profiled blocks, prefix references cut the median span of prompt arrivals from 326 to 28 ms on the pipe path. The median number of mixed prefill/decode steps fell from four to zero and the worker p99 emission gap fell from 68 to 13 ms. With prefix references, switching the return channel to PTY reduced the profiled client gap from 106 to 66 ms. Six separate unprofiled confirmation bursts gave the 34 ms median below. A final smoke run recorded 159 ms. [Factorial profiles, confirmation and smoke trace](../experiments/v07/README.md)

![Per-burst RTX throughput and gap with medians marked](rtx-v07-confirmation.png)

### MI300X: the same codec with a different inference engine

All 16 vLLM bursts hit the primed cache on every request, restoring 38,400 input IDs. Prefix uploads improved worker throughput with both return channels. With prefix uploads the worker p99 stayed near 18 ms, while the client p99 changed from 95 ms over a pipe to 48 ms over PTY. One prefix/PTY burst still reached 103 ms. This identifies a delivery effect without attributing it to a specific network component. [MI300X traces and timing boundaries](../experiments/mi300x/README.md)

![MI300X four-way transport experiment with individual bursts visible](mi300x-transport.png)

### RTX 3090: aggregate speed and individual experience

Each concurrency limit replayed all 100 prompts on the same 310 W worker. From 16 to 100 outstanding requests, aggregate client throughput rose from 1,630 to 3,674 tok/s while median per-user decode fell from 218 to 106 tok/s. Worker p99 gaps stayed near 16 ms at both loads. Client p99 gaps rose from 26 to 227 ms. At concurrency one, pooled decode speed was 399 tok/s and serial end-to-end throughput was 153 tok/s. [Raw traces and rate definitions](../experiments/concurrency/README.md)

![RTX scaling at four outstanding-request limits](../experiments/concurrency/scaling.png)

## Four engines with the same prefix

What does a cache hit buy a user? On the shared-prefix burst, caching improved throughput and shortened median and p99 TTFT for all four engines under both starting conditions. Streaming gaps moved in different directions. Each comparison below pairs the same inputs, scheduler and prefix state with cache off and on. Each bar summarizes eight 100-request bursts.

![Cold cache throughput and client latency by engine](four-engine-cold.png)

**Reuse during simultaneous arrivals.** Starting empty, the two lab policies and vLLM each recorded a median 99% request hit rate and reused 73.90% of input tokens. SGLang recorded 92% and reused 68.67%. Shortest-first delivered 3,533 tok/s at a 92 ms p99 gap. Large initial prefill delivered 3,436 tok/s at an 80 ms gap. The counters establish how much reuse occurred. They do not identify the scheduler decision responsible for each miss.

![Primed cache throughput and client latency by engine](four-engine-warm.png)

**Equal reuse still produced different waits.** With the prefix primed, all four engines reused 74.65% of input tokens. Large initial prefill gained 698 tok/s and cut p99 TTFT by 519 ms, while its p99 inter-token gap grew by 38 ms. vLLM gained 624 tok/s and shortened its p99 gap by 6 ms. SGLang gained 277 tok/s and shortened its p99 gap by 72 ms. These outcomes distinguish time spent waiting for the first token from pauses once streaming starts.

**Memory and scope.** Shortest-first added 65 MiB of median sampled peak device memory cold and 68 MiB primed. vLLM stayed at 22,863 MiB in all four conditions. NVML sampled whole-device usage every 10 ms, including reserved memory. Shorter peaks may fall between samples. The original cache-off random burst ran on a separate 370 W 3090 and used different prompt IDs. Cache-effect estimates use the matched off controls on the 310 W shared-prefix pod. Greedy EOS can change output length, and the shared client counts actual generated IDs. [Raw measurements and runtime environments](../experiments/comparison/results/rtx3090-shared/) · [Random-burst control](../experiments/comparison/README.md)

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

## v0.8.0 · Where the delivery delay accumulated

The earlier concurrency sweep recorded a median client p99 gap of 227 ms and a worker p99 of 16 ms. Matching consecutive tokens by request revealed that the worker typically took only 10.6–11.1 ms to emit the token pairs in the client's slowest 1%. In two new single-connection TLS trials the sender filled a ten-segment congestion window on a 313–319 ms round trip. The eleventh frame arrived after 254 or 358 ms, followed within 0.1 ms by the next frame. This demonstrates how delivery can bunch up ready tokens. The historical SSH traces do not contain the TCP counters needed to reconstruct each original stall.

![Delivery throughput, first-token latency and inter-token gap at two receiver locations](v08-placement.png)

The paired candidate uploaded four self-contained shared-prefix groups and sent successive frames over six TLS connections, with a second copy of each stripe. The client timed each frame when it could deliver it in order. Both prompt packaging and return transport changed together. Three candidate bursts cleared the throughput threshold and three cleared the gap threshold. Their intersection contains just two bursts.

![Individual remote and on-pod bursts against both targets; B1 through B4 identify the remote striped trials](v08-bursts.png)

B1 delivered 3,699 tok/s but paused for 90.31 ms at p99. B2 streamed within 38.05 ms but delivered only 3,393 tok/s. B3 and B4 passed both thresholds at 3,656 and 3,654 tok/s with gaps of 24.38 and 53.45 ms. None of the four preserved the historical 635 ms median and p99 TTFT. Moving the SSH receiver onto the pod brought the client and worker p99 gaps to approximately 13 ms in all six runs. This placement also changes the client host and OS and leaves onward delivery to the end user unmeasured. [Trace data and methodology](../experiments/v08/README.md)

## v0.9.0 · Which delays survive warm connections?

One v0.8 throughput miss began with the fourth group of 25 prompts arriving 325 ms behind the first. Only 75 requests received a token in the first worker frame. In the separate streaming-gap miss, all uploads arrived within 19 ms, yet two output frames accounted for the client's longest gaps. Those observations motivated two experiments on the same primed 100-request Qwen3-0.6B workload.

**Reuse the connections.** Each of six sessions opened four SSH upload lanes and twelve TLS return connections, then carried three bursts. The median burst throughput rose from 3,588 tok/s on fresh connections to 3,676 on reuse, and the client p99 gap fell from 50.4 to 39.8 ms. Median TTFT improved from 665 to 644 ms while p99 TTFT rose from 668 to 683 ms. Two of twelve reused bursts met every target, compared with zero of six fresh bursts. Sessions also retained worker and client process history. [Warm-connection protocol and traces](../experiments/v09/README.md)

![Six sessions, each tracked from fresh connections through two reused bursts](../experiments/v09/warm-connections.png)

**Send a second copy of each upload group.** In a separate six-block crossover, the worker accepted the earliest copy and deduplicated subsequent copies by burst and group. This raised framed prompt traffic from 33,428 to 66,896 bytes. Every redundant burst placed all 100 requests in the first worker output frame. The worst arrival spread dropped from 1,338 to 20.6 ms. Each condition nevertheless had five joint passes across twelve warm bursts.

![Matched single-copy and redundant uploads across the worker and client targets](../experiments/upload/upload-delivery.png)

The seven redundant misses split into **three that missed only TTFT, two that missed only the p99 gap, and two that missed both**. All twelve cleared 3,500 tok/s. One burst had a 1.9 ms arrival spread and 609 ms TTFT but a 65.8 ms p99 gap. Another streamed with a 28.9 ms gap but waited 692 ms for the first token. Once all prompts arrive, prefill and delivery of the first output still count toward TTFT, and later output frames can still reach the client unevenly. [Per-burst scoring and traces](../experiments/upload/README.md)

The 100 ms scheduler window begins at the first worker arrival. Estimated from client submission, the last upload exceeded 100 ms in eleven redundant bursts. In the twelfth, the clock bounds spanned 84–217 ms.

![Clock bounds for submission to last prompt arrival in each warm burst](../experiments/upload/one-way-arrival.png)

## Single-stream long answers on RTX 3090

On one RTX 3090, Qwen3-0.6B delivered **285–318 end-to-end tok/s** for a single request. Inkling 2 Mini delivered **104–106 tok/s** and produced a longer article. Both engines received the same three prompts twice with an 8,192-token cap. The client measured time from submission to the last answer token, including the wait for the first token.

Each row gives the median of two runs on one network path. Decode speed starts at the first token. End-to-end speed includes TTFT. The p99 gap is calculated within each answer before summarizing the two runs. Qwen used our fused BF16 decoder. Inkling used the UD-Q3_K_XL checkpoint with llama.cpp. Both used greedy decoding with thinking, speculative decoding and cross-request cache reuse disabled.

| Engine | Prompt | Output tokens | Decode tok/s | End-to-end tok/s | TTFT ms | p99 gap ms |
|---|---|---:|---:|---:|---:|---:|
| Qwen | SVG | 1,127 | 337.3 | 311.8 | 277 | 23.7 |
| Inkling | SVG | 4,866 | 107.3 | 105.9 | 597 | 52.4 |
| Qwen | Prose | 1,091 | 348.2 | 317.9 | 301 | 25.1 |
| Inkling | Prose | 8,192 | 105.3 | 104.3 | 790 | 69.2 |
| Qwen | Code | 8,192 | 288.3 | 284.9 | 346 | 31.0 |
| Inkling | Code | 3,329 | 107.5 | 105.4 | 639 | 73.0 |

Across the two repeats, Qwen code averaged 333 tok/s in the first 1,000 tokens and 248 in tokens 7,001–8,000. Inkling prose averaged 110 and 103 tok/s in those windows. These were the only two cases to reach 8K. The models used different tokenizers, weights and runtimes, so the comparison describes the deployed systems.

Qwen returned 972 words for the 5,000-word prose request. Inkling reached the cap with 5,155 whitespace-delimited words. On code, Qwen hit the cap inside a string literal. Inkling stopped naturally with Python that passed a syntax check. Both SVG outputs parsed as XML. Visual fidelity, prose quality and program behavior were unscored.

![Single-stream decode speed per 1,000 output tokens](../experiments/long_answers/decode-by-segment.png)

![Remote client TTFT and p99 inter-token gap](../experiments/long_answers/client-latency.png)

[Per-request measurements and generated answers](../experiments/long_answers/README.md)

## Verifying repeated continuations at 8K

On one RTX 3090, Qwen3-0.6B delivered **646.4 client tok/s over the final 1,000 tokens** of the 8,192-token code answer, up from 242.0 with the original decoder. All four candidate runs exceeded 300 tok/s and matched every reference token ID and the decoded text.

At cache positions 512 and 8,192, isolated attention took 30.2 and 61.6 microseconds per layer. Across 28 layers, that increase accounts for an estimated 81% of the measured increase in decoder step time. Update fusion reached 255.7 final-1K tok/s. Fusion with eight fixed attention splits reached 226.4.

After 6,800 generated tokens, the candidate looks for the same five-token suffix earlier in the answer. It proposes up to three following IDs and uses Qwen to verify them in one causal pass. On this repetitive code answer, 390 verification calls delivered 1,390 tokens. The answer still ended mid-string at the length cap. The measurement establishes output preservation on this prompt.

Across four matched pairs, whole-answer throughput rose from 281.1 to 319.2 tok/s. Median client time to first token (TTFT) rose from 411.2 to 433.8 ms, while the median of the per-answer p99 inter-token gaps fell from 30.1 to 22.3 ms. **One of four pairs** improved throughput and kept both client latency measures at or below its control.

Client TTFT increased in three pairs, by 7.6, 10.7 and 139.4 ms. Client p99 gap improved in three pairs. At the worker, median TTFT fell from 26.2 to 21.8 ms and p99 gap rose from 4.27 to 5.43 ms as verified tokens arrived in groups. Drafting starts well after the first token, and these runs do not isolate the cause of the remote TTFT variation.

![Final-1K speed, first-token latency and p99 gap for each matched Qwen pair](../experiments/v11/paired-client.png)

![GPU timings by cache position and final-1K rates for individual Qwen and Inkling runs](../experiments/v11/late-decode.png)

Inkling 2 Mini ran two 8,192-token prose requests per sampling setting on the same RTX 3090. All four reproduced the reference IDs and text. Backend sampling raised final-1K throughput from 98.5 to 102.5 tok/s and whole-answer throughput from 99.2 to 102.7 tok/s. Client TTFT fell from 835.8 to 810.8 ms, while client p99 gap rose from 46.3 to 71.2 ms. Worker p99 gap fell from 12.8 to 11.7 ms. Each setting ran in a separate block on one network path.

[Paired differences](../experiments/v11/paired.csv) · [Individual measurements](../experiments/v11/trials.csv)

## Questions the evidence leaves open

How often does suffix verification help on unfamiliar prose or code with fewer repeated sequences? Can remote TTFT and p99 gap both stay within their controls across more network paths? How much prefix reuse survives when real arrivals interleave tenants and evict entries? The published traces provide controls for each question.

[The burst-serving retrospective](blog/from-106-to-3000.md) · [The single-stream retrospective](blog/one-long-answer.md)
