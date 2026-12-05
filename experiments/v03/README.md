# Burst scheduling on a single RTX 3090

This experiment measures how long clients wait when all 100 Qwen3-0.6B requests arrive together. Each trial transfers the same 50,530 prompt IDs through four warm SSH uploads, streams generated IDs back, and ends when the client receives the final token. Timings include sorting, serialization and network transfer. Model load, connection setup and graph warmup happen before the burst. Greedy EOS termination can change output counts across batch shapes. Throughput counts actual output tokens.

The control runs the v0.2 FIFO scheduler. Both candidates send the shortest prompts first, pack the full vocabulary IDs losslessly into 18 bits each, and continue decoding active streams while admitting new prompts. In a mixed step the two groups share dense projections and feed-forward layers. New prompts use causal variable-length attention and active streams attend to their existing KV slots. The budget limits new prompt tokens per admission step. Short-first scheduling assumes the whole burst is available to order.

Each confirmation session alternates control and candidate in counterbalanced pairs on the same warm Runpod RTX 3090 (310 W limit). Table entries are medians of six per-burst measurements. TTFT starts at common client arrival. The p99 gap is the 99th percentile of client-observed intervals between consecutive tokens within requests.

| Session / scheduler | Output tok/s | p50 TTFT ms | p99 TTFT ms | p99 gap ms | Bursts at 3K |
|---|---:|---:|---:|---:|---:|
| 4096 control | 3021 | 900 | 1342 | 168 | 4/6 |
| Mixed 4096 | 2940 | 803 | 1449 | 139 | 2/6 |
| 8192 control | 2681 | 1087 | 2085 | 141 | 2/6 |
| Mixed 8192 | 2997 | 692 | 1409 | 155 | 3/6 |

At 4096, earlier first tokens and smoother streaming cost 81 output tok/s and added 107 ms to p99 TTFT. At 8192, TTFT improved at both percentiles and three runs cleared 3000, but the typical p99 inter-token gap grew by 14 ms. Neither repeated comparison established all three goals together. The change in control medians between sessions makes within-session comparisons important.

The full traces include every trial, including slow bursts. The exploratory mixed sweep found a 48.5 ms p99 gap at a 2048-token budget, with throughput falling to 2857 tok/s. A separate experiment that sent output through a forwarded SSH connection produced p99 gaps above 350 ms at several budgets. Both sweeps used two trials per policy.

## Verification and reproduction

The GPU check compared mixed-step logits against separate prefill and decode for four rows. All four greedy IDs matched, with a maximum absolute logit difference of 0.223. Five requests completed in the slot reuse check. This samples implementation correctness. Full-sequence numerical equivalence remains unverified.

Use the v0.2 wire benchmark setup with the updated decoder and wire harness. Also copy burst_policy.py beside wire.py on the worker. Run from the repository root with your SSH connection arguments and the following options. Substitute mix8192 for mix4096 to reproduce the second session.

```sh
python experiments/v02/wire.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --lanes 4 --group 4 --bucket-step 8 --policies baseline,mix4096,mix4096,baseline,baseline,mix4096,mix4096,baseline,baseline,mix4096,mix4096,baseline --out results
python experiments/v03/summarize.py results
```

[Confirmation traces at 4096](results/confirmation/) and [8192](results/confirmation8192/) include IDs, client timestamps and worker timing. [GPU correctness evidence](results/gpu-check.json).

## Profiling the 4096-token throughput difference

In the six archived confirmation bursts per policy, median worker span rose from 2.680 to 2.767 seconds. Median client duration outside that span rose from 0.363 to 0.368 seconds. Median output counts were 9289.5 and 9295.5 respectively. Worker span includes waiting for uploads, scheduling, model execution and writing events. These measurements locate the loss within the worker interval but cannot attribute it to a kernel.

The optional --profile-steps flag records each step as [kind, emitted tokens, engine wall seconds, packet write wall seconds] under step_profile in the trial JSON. Engine time includes receiving the GPU-produced IDs on the host. Packet write time ends when the worker flushes the packet. Run instrumented trials for diagnosis and separate uninstrumented trials for the client latency comparison.

The experimental mix4096-upload policy combines input IDs, slot indices, positions and cumulative prompt lengths into one host-to-device transfer on admission, then uses contiguous tensor views for each field. It preserves the original 4096-token admission limit and mixed batching logic. Its speed and latency still require GPU confirmation.

## Single-upload results on the RTX 3090

The same 100-request burst ran on a Runpod Community Cloud RTX 3090 with a 310 W power limit, driver 580.65.06 and the v0.2 BF16 software stack. The uninstrumented confirmation used all six permutations of three policies in one warm session. All 18 bursts completed above 3000 output tok/s. Each table entry is the median of six trial statistics.

| Policy | Client output tok/s | p50 TTFT ms | p99 TTFT ms | p99 gap ms | Worker span ms | Generated IDs |
|---|---:|---:|---:|---:|---:|---:|
| FIFO control | 3098 | 814 | 1301 | 156 | 2683 | 9277.5 |
| Mixed 4096 | 3076 | 696 | 1374 | 87 | 2706 | 9291.5 |
| Mixed 4096, single upload | 3102 | 689 | 1369 | 88 | 2713 | 9478 |

The candidate cleared the throughput target in each run and improved both targeted latency medians against FIFO. The p99 first-token wait rose by 69 ms. The original 4096 policy also cleared the throughput target in this session. Single upload raised observed throughput by 26 tok/s over the original, but its median worker span was 7 ms longer and its median generated count was higher. Greedy EOS and arrival-dependent batching permit different output lengths. This comparison does not establish a 26 tok/s transfer optimization in isolation.

Three additional instrumented bursts per policy measured median total admission-step time of 910 ms for FIFO, 1049 ms for mixed and 1047 ms for single upload. This includes decode work performed inside mixed steps. Median pure-decode totals were 1999, 1656 and 1645 ms respectively. Some profiled bursts had hundreds more decode steps as uploads arrived at different times. Phase medians come from separate trial distributions and need not sum to a typical burst. Event encoding and writes typically used about 1 ms per burst. The earlier 81 tok/s deficit varied across sessions. These measurements show that combining the four transfers removed little admission time relative to the time spent executing mixed steps.

Under a fixed admission schedule, the two upload paths produced identical request IDs, generated tokens and completion flags across 239 events in 38 steps for 23 requests. Run check_upload.py on the worker for this check.

[Uninstrumented client traces](results/upload-confirmation/) · [Per-step worker profiles](results/upload-profile/) · [Fixed-schedule GPU check](results/upload-gpu-check.json)
