# Long answers on a single RTX 3090

## Results

Client measurements are medians of two runs. Both repeats produced the same answer length for each model and prompt. The p99 column summarizes each run's 99th-percentile inter-token gap.

| Engine | Prompt | Output tokens | Decode tok/s | End-to-end tok/s | TTFT ms | p99 gap ms |
|---|---|---:|---:|---:|---:|---:|
| Qwen | SVG | 1,127 | 337.3 | 311.8 | 277 | 23.7 |
| Inkling | SVG | 4,866 | 107.3 | 105.9 | 597 | 52.4 |
| Qwen | Prose | 1,091 | 348.2 | 317.9 | 301 | 25.1 |
| Inkling | Prose | 8,192 | 105.3 | 104.3 | 790 | 69.2 |
| Qwen | Code | 8,192 | 288.3 | 284.9 | 346 | 31.0 |
| Inkling | Code | 3,329 | 107.5 | 105.4 | 639 | 73.0 |

On the code prompt, Qwen averaged 333 tok/s over the first 1,000 output tokens and 248 over tokens 7,001–8,000. On the prose prompt, Inkling went from 110 to 103 tok/s over those same windows. Qwen's article ended at 972 words against a 5,000-word target. Inkling produced 5,155 whitespace-delimited words and reached the token cap. Both SVGs parsed as XML. Inkling's Python parsed, while Qwen's code reached the cap mid-string.

![Decode throughput by 1,000-token segment](decode-by-segment.png)

![Client TTFT and p99 inter-token gap for each run](client-latency.png)

[Per-request metrics](summary.csv) · [Per-segment metrics](segments.csv) · [Raw traces and generated answers](results)

## Workload and timing

One 24 GiB, 350 W Runpod Community RTX 3090 ran the models sequentially. There was one outstanding request at a time. Both systems used the same UTF-8 user messages, their own chat templates and tokenizers, greedy decoding, thinking disabled, and an 8,192 generated-token ceiling. Natural EOS was honored. Each adapter warmed up on a separate short greeting before timing. The SVG prompt came from [Axel's published benchmark packet](https://axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090); the prose and Python prompts are fixed in [prompts.json](prompts.json). Each model ran SVG, prose, code, followed by code, prose, SVG on a persistent connection. Results describe two observations on one network path and one prompt of each kind.

- **Qwen** used our CompactQwen fused BF16 decoder, Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, one GPU slot, 10,240 context, CUDA graph decode, and the original model tokenizer. No cross-request KV reuse.
- **Inkling** used prototux's RTX 3090 llama.cpp build and Unsloth's 13.6 GB UD-Q3_K_XL conversion. CUDA inference, full layer offload, Q8_0 KV, one 10,240-token slot, Flash Attention, DSpark off, text only. Each completion explicitly disabled prompt caching. Archive SHA-256 for the server layer and SHA-256 for the GGUF are pinned in [stage_inkling.sh](stage_inkling.sh). The published amd64 image manifest was sha256:91754446c132f8fd697610185acc8b1ad6e41042b9292c304c0eafe2acb88efb. [Upstream build](https://github.com/prototux/llamacpp-inkling2mini/tree/694eb0e30c7204d463f6910c395915a28b940977) · [Hardware and runtime](runtime.txt)
- The Windows client submitted text over SSH and timestamped newline-framed token-ID deliveries with its monotonic clock. For Qwen the adapter called the decoder directly. For Inkling it consumed the on-pod llama-server stream. TTFT includes upload, templating, prefill and remote delivery. Stream p99 pools consecutive answer-ID receipt intervals within **one answer**. IDs in the same delivery share a timestamp. Every raw trace also retains worker elapsed time at relay, token IDs, completion receipt time, stop reason, and complete text.
- Decode tok/s divides N−1 transitions by the first-to-last answer-token interval. End-to-end output tok/s divides N by submit-to-last-answer-token time. For the first 1,000 tokens the segment has 999 transitions; subsequent full segments have 1,000. The final partial segment is plotted at its true endpoint. Inkling's trailing end-message and end-sampling IDs are preserved in raw traces and omitted from answer metrics, matching Qwen's exclusion of stop IDs. Model tokenizers differ. Equal token counts need not represent equal amounts of text.
- Output checks parse SVG XML and Python syntax after stripping an outer Markdown fence, and count whitespace-delimited prose words. They do not grade visual fidelity, certify program behavior, or treat a length-capped partial answer as complete.

## Reproduce

Use the repository's [3090 dependency and pinned Qwen checkpoint setup](../../docs/deploy.md). Put qwen_compact.py, qwen_kernels.py, rtx_benchmark.py and worker.py in /tmp/long on the GPU pod. Run the client from this checkout, using the same direct SSH host and port for both legs.

~~~sh
python experiments/long_answers/client.py --model qwen --host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN_HOSTS"
# On the pod, after Qwen has exited:
bash stage_inkling.sh
bash start_inkling.sh
# On the client, once llama-server is healthy on pod loopback:
python experiments/long_answers/client.py --model inkling --host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN_HOSTS"
python experiments/long_answers/report.py
~~~

[Raw traces](results/) · [Per-answer measurements](summary.csv) · [Per-segment measurements](segments.csv)
