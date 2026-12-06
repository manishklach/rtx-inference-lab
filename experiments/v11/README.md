# v0.11.0 long-context decode investigation

**Qwen exceeded 300 client tok/s in the last 1,000 tokens on four of four suffix-verification runs. All 8,192 output IDs and the decoded text matched the released code answer every time. One of four matched pairs also kept both client latency metrics at or below its control.**

| Four paired runs, median | Last 1K client tok/s | Whole-answer end-to-end tok/s | Client TTFT | Client p99 gap | Worker TTFT | Worker p99 gap |
|---|---:|---:|---:|---:|---:|---:|
| Original decoder | 242.0 | 281.1 | 411.2 ms | 30.1 ms | 26.2 ms | 4.27 ms |
| Four-position suffix verification | 646.4 | 319.2 | 433.8 ms | 22.3 ms | 21.8 ms | 5.43 ms |

The client p99 gap improved in three pairs. TTFT rose in three pairs, by 7.6, 10.7 and 139.4 ms. The candidate begins drafting only after token 6,800, so the first token follows the baseline prefill path. The worker timings and remote variation do not establish a cause for the client TTFT differences. At the worker, verified tokens arrive in groups and median p99 gap increased by 1.16 ms.

Each answer used 390 successful verifier calls to deliver 1,390 tokens, with scalar fallback for the other two positions after activation. All four ended at the same length cap. The throughput gain depends on repetition in this particular code answer.

The two separate preliminary trials with fused decode updates reached a median 255.7 last-1K client tok/s. Fused updates with eight fixed attention splits reached 226.4. Both preserved every ID. The successful suffix candidate uses the original scalar decode graph before activation.

![Paired client throughput and latency](paired-client.png)

![Fixed-position CUDA timings and individual remote trials](late-decode.png)

The first two suffix pairs ran candidate then control, and the next two ran control then candidate. Controls C–F are the four matched trials. Controls A and B belong to the earlier fusion experiment. Each trial used a fresh warmed worker and a persistent SSH connection for the answer. The primary score covers tokens 7,193–8,192. The historical 248 tok/s figure covered tokens 7,001–8,000. [Paired differences](paired.csv) · [All 18 measured requests](trials.csv) · [Generated text, IDs and both clocks](results/)

## Release baseline

Two v0.10.0 traces per model provide the starting measurements. Run trace_profile.py locally to recompute these median rates from worker and remote-client timestamps.

| Model and answer | First 1K worker / client | Tokens 7001â€“8000 worker / client | Last 1K worker / client |
|---|---:|---:|---:|
| Qwen code | 340.06 / 333.01 | 248.05 / 247.96 | 247.30 / 244.98 |
| Inkling prose | 109.73 / 110.10 | 103.12 / 102.77 | 103.13 / 102.28 |

Rates are generated tok/s. The last 1K covers tokens 7193â€“8192 and includes the interval from token 7192 to 7193. Most of the Qwen slowdown was already present at the worker. Context-length-dependent KV attention is a hypothesis. The traces alone cannot apportion time among attention, other decoder kernels, and runtime overhead.

## What changes inside a Qwen decode step

The 350 W Secure Cloud RTX 3090 used driver 595.112.07, PyTorch 2.8.0+cu128, FlashAttention 2.8.3 and an EPYC 7C13 host. The model has 28 layers, eight KV heads per layer, 128 values per head and BF16 keys and values. At position 512 the historical KV payload for one decode step spans 56 MiB across the layers. At 8,192 it spans 896 MiB. These figures describe tensor sizes, not measured DRAM transactions.

| Cache position | Baseline decoder | Fused decoder | Isolated one-layer KV attention |
|---:|---:|---:|---:|
| 512 | 2.875 ms | 2.834 ms | 30.2 Âµs |
| 4,096 | 3.180 ms | 3.142 ms | 36.9 Âµs |
| 8,192 | 3.959 ms | 3.918 ms | 61.6 Âµs |

Multiplying the isolated attention-time increase by 28 gives 0.88 ms, about 81% of the observed 1.08 ms increase in full decoder time. This estimates the contribution from a separate microbenchmark. It is not an additive per-kernel trace. At 300 tok/s the entire client budget is 3.33 ms per output token. Update fusion saved only 0.04 ms per step at 8K.

The fixed-split sweep tested 1 through 128 splits against automatic selection. Eight splits narrowly led on the random single-layer input, 65.0 Âµs versus 65.9 Âµs for automatic selection. The end-to-end trials below check whether that difference survived full-model execution. [GPU event samples](gpu-profile.jsonl) Â· [Split sweep](splits.jsonl)

## Qwen GPU experiment

Stage the v0.11 worker and decoder as in the [single-stream setup](../long_answers/README.md). In the same Python environment run profile_gpu.py with qwen_compact on PYTHONPATH. It times one layer of cache attention and the whole captured decoder at three positions, with six alternating measurements and CUDA events. Synthetic KV contents make these kernel timings diagnostic only.

For client confirmation run client.py with the usual SSH arguments, --model qwen --prompt code --repeats 1 and a fresh --output directory per trial. Alternate the baseline and --fused-decode order across paired blocks on the same GPU. The release enabled update fusion after the baseline decode graph had been captured. The candidate captures and selects a fused graph, leaving prefill and weights identical. Use compare.py CONTROL/code-1.json CANDIDATE/code-1.json after each pair. It checks every generated ID and the decoded text against the release, then tests above 300 client tok/s in the final 1K and no increase in client TTFT or p99 gap. Record all pairs, including misses.

## Inkling 2 Mini on the same RTX

Two 8,192-token prose requests used the default backend sampler, followed by two with backend sampling disabled. All four matched the released answer IDs and text. On this GGUF and 3090 the default had a 4% late-decode throughput advantage. Client delivery tails moved in the opposite direction from worker tails, and each treatment ran as a separate block on one network path.

| Greedy sampling | Final 1K client tok/s | End-to-end tok/s | Client TTFT | Client p99 gap | Worker p99 gap |
|---|---:|---:|---:|---:|---:|
| Backend sampling on | 102.5 | 102.7 | 810.8 ms | 71.2 ms | 11.7 ms |
| Backend sampling off | 98.5 | 99.2 | 835.8 ms | 46.3 ms | 12.8 ms |

Numbers are medians of two per-answer measurements in each mode. The small sample and fixed treatment order limit conclusions about network latency.

The release already ran the full GGUF on a 3090. To reproduce the sampler test, restart the same server with INKLING_BACKEND_SAMPLING=0 and compare with the default value 1. Run client.py --model inkling --prompt prose with separate --output directories for each treatment. Keep greedy decoding, the pinned GGUF, eight-thousand-token cap and the SSH path fixed. Compare generated IDs, TTFT, delivery gaps and the final 1K rate. An H200 run would be a separate hardware comparison.

## Verifying repeated continuations

The optional --suffix-width 4 experiment activates after 6,800 generated tokens. It indexes five-token suffixes within the current response and proposes up to three subsequent IDs from their most recent earlier occurrence. A CUDA graph runs the target Qwen model across the current token and the three proposed inputs with causal cache attention. The worker emits only the matching prefix and the target model's next prediction. After disagreement it resumes at the first unconsumed KV position, overwriting rejected slots. Prefix lookup is reset on every request. The released answer is read only by the offline scorer.

This amortizes weight and history reads over several output positions. Batched BF16 verification can round differently from the one-token reference graph, so equality is checked on all 8,192 IDs and decoded text after each run. The historical code answer is repetitive and ends mid-string at the cap. Preserving it measures decoder correctness for this workload, not an improvement in code quality.

To reproduce, stage suffix_verify.py alongside worker.py on the pod. Run client.py with --suffix-width 4 --model qwen --prompt code and a fresh --output directory. Keep the control at its default decode settings.
