# Qwen3-0.6B on the RTX 3090 · v0.2.0 experiments

Our BF16 decoder delivered **3,084 generated tokens/s median** across ten confirmation bursts at the remote client. Nine crossed 3,000. Every trial uploaded all 50,530 prompt IDs after the timer started and returned every generated token to the client. We also replayed the original 29 token disagreements on a second RTX 3090 with the original software stack.

## Throughput and streaming latency

| Configuration | Client burst output tok/s | Paced TTFT p50 | Paced TTFT p99 | Paced inter-token latency p99 |
|---|---:|---:|---:|---:|
| Dense v0.1 decoder on this card | 106 | 3,386 ms | 10,462 ms | 131 ms |
| Packed prefill, slot reuse and graph decode; original JSON transport | 1,157 | 407 ms | 943 ms | 36 ms |
| Fused kernels, 100 slots and larger prefills; original JSON transport | 1,849 | 477 ms | 1,370 ms | 39 ms |
| Fused decoder, finer graph sizes and four binary upload connections | **3,084** | **477 ms** | **1,631 ms** | **37 ms** |

The dense, packed, and JSON-fused burst rows are single runs. The last burst row is the median of ten replays in a fresh warm session with the settings fixed. Each paced row is one 100-request Poisson replay at 1.8 requests/s. TTFT starts at scheduled client arrival. ITL pools consecutive receipt times within requests. SSH buffering can deliver several events together. The paced trace offers too few requests to measure peak capacity.

Under the **all-at-once burst**, the confirmation runs had a median trial TTFT p50 of **911 ms** and a median trial ITL p99 of **155 ms**. A client measuring the paced trace saw much shorter gaps. Across five initial trials, two crossed 3,000 and the median was 2,970. Across the ten confirmation trials the range was **2,848–3,138**. The connections and model were warm; prompt serialization, upload, scheduling, prefill, decode and streamed token receipt are inside the client timer. Text tokenization, connection setup and CUDA graph capture are outside. Greedy EOS stopping produced 9,111–9,434 output tokens per confirmation trial. No prompt prefix cache was used.

## What changed

The synchronized dense profile spent **61.0 s decoding** and **5.0 s on prefill**. Only 9,097 of 22,460 decode row slots emitted a token. Finished requests occupied the other 59.5% until their static batch drained. These are row counts; the counts alone do not quantify the GPU time recoverable.

The new scheduler packs variable-length prompts, admits waiting requests and returns a KV slot immediately at EOS or the token limit. Decode uses FlashAttention with a contiguous per-slot KV cache, combined projection matrices, and CUDA graphs. The fused variant adds Triton RMSNorm, Q/K normalization with RoPE, and SwiGLU kernels. The final configuration uses 100 slots, a 1,280-token context, an 8,192-token prefill budget, and additional decode graph sizes every eight rows. Each padding lane uses a distinct free cache slot.

Transport also mattered. The fused decoder with a single JSON message reached **1,849 tok/s**, or **2,239** with compressed prompt groups. A single binary upload connection with coarse graph sizes reached a median **2,166** across three runs. Four independent SSH uploads feeding one engine reached **2,877** with the same coarse graphs; this experiment also changed prompt group size from eight to four. The final configuration retained four uploads, one return stream, and group size four. The reported stages combine changes and their gains should not be added as independent effects.

## Why the 29 archived continuations diverged

For each disputed request we found the first different token, supplied the common prefix, and compared the two candidate logits. This avoids attributing later differences to the model after it has already consumed different text. Seven disagreements were on the first output token.

* The original-stack dense replay reproduced **29/29** archived dense choices. A Hugging Face FP32 reference with TF32 disabled picked the dense candidate **15 times** and Huang’s **14 times**. Both archived choices were in the reference top two on 26 requests and in the top three on all 29. The median top-two FP32 gap was **0.0374 logits**.
* The two disputed IDs had **identical maximum BF16 logits on 13 dense decisions**. Holding the final hidden vector and weights fixed and evaluating just the vocabulary projection in FP32 changed 11 dense decisions, including ten flips to Huang’s archived token. Rounding only the FP32 reference logits to BF16 changed ten argmax decisions. These are overlapping controls.
* Switching just the single-request Hugging Face BF16 evaluation between cached incremental decode and full-prefix recomputation changed 11 predictions. Disabling compilation in the otherwise identical Huang replay changed eight. There is concrete sensitivity to execution path as well as to output rounding.
* The compiled Huang replay recovered **16/29** archived Huang choices at the exact disputed positions. Two fresh unforced Huang runs agreed on all 100 full outputs with each other and on 66 with the original archive. Across all controls we observed both archived choices for **25/29** cases. For request IDs **0, 4, 41 and 72**, Huang’s historical choice remained unreproduced. The archive contains tokens and timestamps but no historical logits, so we cannot identify its exact arithmetic cause on those four.

The [per-request CSV](decisions.csv) includes both token IDs, zero-based divergence position, FP32 ranks and score difference, and each intervention's actual winner. [Dense and reference logits](results/divergences.json) · [Compiled Huang logits](results/huang-logits.json) · [Eager Huang logits](results/huang-eager.json)

## Validation

All fused pointwise kernel checks matched their PyTorch BF16 counterparts exactly on the sampled tensors. A two-slot test exercised five requests with uneven lengths and verified slot reclamation. Sixteen of 17 generated tokens matched an independent FP32 argmax, and the remaining token was 0.0321 logits below the winner. On one full fused burst, Hugging Face BF16 teacher-forced checks matched **637/653** tested positions across the first eight generated tokens per request. These checks cover the sampled positions; full greedy parity remains open. [GPU checks](results/gpu-check.json) · [Fused burst reference check](results/fused-ref.json)

## Reproduce

Clone with submodules. For the historical decision replay use Huang's final tag in `/tmp/final` with its frozen environment, Python 3.14, PyTorch 2.15.0+cu132 and FlashInfer 0.7.3. The Secure Cloud RTX 3090 used driver 595.112.07. Copy the archived root files `qwen-ours-burst.json` and `qwen-final-burst.json` plus `qwen_dense.py`, `diagnose.py` and `huang_logits.py` to `/tmp`. From the final checkout run:

```bash
.venv/bin/python /tmp/diagnose.py
.venv/bin/python /tmp/huang_logits.py
.venv/bin/python /tmp/huang_logits.py --eager
.venv/bin/python /tmp/huang_logits.py --group=8
.venv/bin/python /tmp/huang_logits.py --group=1
.venv/bin/python /tmp/huang_logits.py --free
```

For performance, use a single 24 GB RTX 3090 and a separate `/tmp/final/.venv`. The Community Cloud measurements used Python 3.12.3, PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 4.57.6, FlashAttention 2.8.3 and NVIDIA driver 570.211.01. Install the FlashAttention wheel matching PyTorch, CUDA, Python and C++ ABI. Use the same pinned Huang checkout for its datasets and metrics. Copy `qwen_dense.py`, `qwen_compact.py`, `qwen_kernels.py`, `qwen_stream.py`, and the Python files from this experiment directory to `/tmp` on the worker. The model weights are pinned to snapshot `c1899de289a04d12100db370d81485cdf75e47ca`.

Run the following on the client from the repository root. Provide the pod SSH host, port, key, and a known-hosts file. The binary server binds its additional upload sockets to pod loopback and accepts them through SSH forwarding. Use a new output directory for each run you want to retain.

```bash
export HOST=root@YOUR_POD_HOST PORT=YOUR_SSH_PORT KEY=/path/to/key KNOWN=/path/to/known_hosts
python qwen_client.py ours burst --host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN" --output-dir replay/dense
python qwen_client.py ours paced --host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN" --output-dir replay/dense
python experiments/v02/wire.py --host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN" --capacity 100 --budget 8192 --bucket-step 8 --lanes 4 --group 4 --repeats 10 --out replay/confirmation
python experiments/v02/wire.py --host "$HOST" --port "$PORT" --key "$KEY" --known-hosts "$KNOWN" --capacity 100 --budget 8192 --bucket-step 8 --lanes 4 --paced --repeats 1 --out replay/paced
```

The [raw result directory](results) contains IDs and per-token receipt timestamps. Run `python experiments/v02/summarize.py` to regenerate the decision CSV and trial aggregates. Run `python -m unittest discover -s tests -v` to verify the traces and framing. The dense profile, scheduler sweep, and fused GPU smoke test run on the pod from `/tmp/final` via `.venv/bin/python /tmp/profile_dense.py`, `.venv/bin/python /tmp/sweep.py`, and `.venv/bin/python /tmp/check_gpu.py`.
