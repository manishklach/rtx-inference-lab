# RTX inference lab

**v0.2.0 development:** our Qwen3 decoder reached **3,084 client-observed output tokens/s median** on one RTX 3090 across ten burst replays. The same configuration had a paced median TTFT of 477 ms and p99 inter-token latency of 37 ms. The [experiment report](experiments/v02/README.md) includes the fixed-configuration confirmation, GPU checks, and a first-token decision audit for all 29 historical disagreements. The sections below retain the v0.1.0 baseline.

How much throughput reaches a user on one RTX 3090, and how long do they wait between tokens? This repository follows two experiments: a DistilGPT2 decoder built with PyTorch primitives, then a BF16 Qwen3-0.6B port compared with Eason Huang’s KV-cache baseline and compiled final engine. The raw client traces include every generated token ID and receipt timestamp.

## Qwen3 results

**Huang’s final engine crossed 3,000 generated tokens/s inside the pod. The fastest remote-client run reached 2,566 tokens/s.** All three engines ran on the same 24 GB RTX 3090 in Runpod EU-CZ-1.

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

### Our decoder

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

Our decoder retains batch slots until the batch finishes. Huang’s final engine combines paged allocation, continuous batching, CUDA graphs, scheduling overlap and compilation. These measurements compare the complete engines; they do not isolate the contribution of each individual optimization.

**Correctness remains open.** On the burst trace, our decoder and Huang’s final engine produced identical full outputs for 71/100 prompts. In a separate Hugging Face BF16 teacher-forced check of up to eight positions per response, our decoder matched 642/656 predictions. Throughput counts the actual output lengths of each run. [Check results](qwen-check.json)

## DistilGPT2 milestone

The fixed workload used 64 requests, 32 input tokens and 32 generated tokens each. The baseline recomputed each prefix. Adding a KV cache at batch one changed throughput from 334 to 320 tok/s. Increasing the cached batch to 32 reached 9,283 tok/s, and batch 64 reached **19,721 tok/s**. A separate warm Runpod Serverless client test returned all 2,048 IDs at **1,838 tok/s** at batch 64. Five of 64 greedy continuations differed from the baseline. Model, workload and transport differ from the Qwen experiment. [Engine timings](rtx3090-engine.json) · [Serverless round trips](rtx3090-roundtrip.json) · [CPU smoke run](cpu-results.jsonl)

## Run and verify

Clone with `git clone --recurse-submodules https://github.com/manishklach/rtx-inference-lab.git`. The `huang-reference` submodule pins the final upstream commit. Installation details, engine tags, model revisions, worker layout, and replay commands are in the [reproduction guide](docs/reproduce.md).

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

Huang authored the two tagged reference engines and benchmark dataset/metrics. Our contributions are the dense decoder port, client transport and timing harness, and these RTX 3090 measurements. [Upstream repository](https://github.com/GuyOnWifi/scheduler) · [Huang’s write-up](https://easonhuang.dev/blog/llm_inference_engine)
