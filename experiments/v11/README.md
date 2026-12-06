# v0.11.0 long-context decode investigation

Two v0.10.0 traces per model provide the starting measurements. Run trace_profile.py locally to recompute these median rates from worker and remote-client timestamps.

| Model and answer | First 1K worker / client | Tokens 7001–8000 worker / client | Last 1K worker / client |
|---|---:|---:|---:|
| Qwen code | 340.06 / 333.01 | 248.05 / 247.96 | 247.30 / 244.98 |
| Inkling prose | 109.73 / 110.10 | 103.12 / 102.77 | 103.13 / 102.28 |

Rates are generated tok/s. The last 1K covers tokens 7193–8192 and includes the interval from token 7192 to 7193. Most of the Qwen slowdown was already present at the worker. Context-length-dependent KV attention is a hypothesis. The traces alone cannot apportion time among attention, other decoder kernels, and runtime overhead.

## Qwen GPU experiment

Stage the v0.11 worker and decoder as in the [single-stream setup](../long_answers/README.md). In the same Python environment run profile_gpu.py with qwen_compact on PYTHONPATH. It times one layer of cache attention and the whole captured decoder at three positions, with six alternating measurements and CUDA events. Synthetic KV contents make these kernel timings diagnostic only.

For client confirmation run client.py with the usual SSH arguments, --model qwen --prompt code --repeats 1 and a fresh --output directory per trial. Alternate the baseline and --fused-decode order across paired blocks on the same GPU. The release enabled update fusion after the baseline decode graph had been captured. The candidate captures and selects a fused graph, leaving prefill and weights identical. Use compare.py CONTROL/code-1.json CANDIDATE/code-1.json after each pair. It checks every generated ID and the decoded text against the release, then tests above 300 client tok/s in the final 1K and no increase in client TTFT or p99 gap. Record all pairs, including misses.

## Inkling 2 Mini on the same RTX

The release already ran the full GGUF on a 3090. For a first controlled experiment, restart the same server with INKLING_BACKEND_SAMPLING=0 and compare with the default value 1. Run client.py --model inkling --prompt prose with separate --output directories for each treatment. Keep greedy decoding, the pinned GGUF, eight-thousand-token cap and the SSH path fixed. Compare generated IDs, TTFT, delivery gaps and the final 1K rate. An H200 run would be a separate hardware comparison.
