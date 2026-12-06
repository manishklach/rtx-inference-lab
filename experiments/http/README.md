# Serving Qwen3-0.6B over HTTP on one RTX 3090

A remote Windows client issued one greedy chat request at a time over an SSH-forwarded HTTP connection. The scalar and suffix model IDs shared a warmed serial decoder on a Community RTX 3090 (24 GiB, driver 580.65.06) and an AMD EPYC 7663 host. The image used PyTorch 2.8.0+cu128, Transformers 4.57.6, FlashAttention 2.8.3, FastAPI 0.165.2 and Uvicorn 0.55.0. Start-up and model loading were outside the client timer. The timer includes the first HTTP connection for each campaign. Per-token timing uses the optional emitted token-ID field, including IDs whose decoded text is empty.

## Archived and fresh four-pair results

The installed CPU replay scored the v0.11 SSH traces at 242.0 versus 646.4 final-1K tok/s, four exact pairs and one joint pass. The fresh HTTP benchmark compared both arms against the archived answer, including all 8,192 token IDs and decoded text.

On remote HTTP, final-1K speed was **242.1 versus 638.3 tok/s** (scalar then suffix). 4/4 pairs were exact, and 2/4 met the relative TTFT and p99-gap gates as well as the throughput goal. Loopback smoke results are recorded separately because the client ran on the GPU host.

## Remote client results

| Workload | Arm | Requests | Exact | TTFT ms | p99 gap ms | End-to-end tok/s | Exact and within both gates | Qualified per timed $ | Board W | J/output token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v011 | control | 4 | 4 | 670.1 | 169.8 | 273.5 | 0 | 0 | 302.1 | 1.08 |
| v011 | candidate | 4 | 4 | 717.7 | 23.8 | 311.9 | 0 | 0 | 305.1 | 0.96 |
| diverse | control | 32 | 32 | 697.9 | 32.1 | 288.3 | 0 | 0 | 291.7 | 0.99 |
| diverse | candidate | 32 | 32 | 659.8 | 44.2 | 298.5 | 4 | 162 | 280.9 | 0.89 |
| public-issues | control | 32 | 4 | 737.6 | 0.1 | 170.9 | 0 | 0 | 208.6 | 0.64 |

Latencies and throughput are medians of per-request metrics. A qualified request is exact, has TTFT at most 635 ms and p99 gap below 54 ms. Energy integrates the sampled GPU board draw over each request's server-side decode and prefill window. The timed compute rate was $0.22/hour. Paired arms use the sum of their HTTP request durations for dollar estimates. The public-issue result uses its whole campaign duration. The full lease also included setup, reference generation and idle time. These timed dollar rates do not predict multi-user capacity.

![Remote client latency thresholds across three workloads](client-qualification.png)

## Four application prompts, 32 pairs

Each prompt appeared eight times per arm. Exactness means matching all IDs, text and finish reason against a separate v0.12 scalar trace. Eligibility for suffix verification starts at output token 6,800. Shorter answers exercise the scalar path in both arms.

| Prompt | Median output tokens (scalar / suffix) | Median output tok/s (scalar / suffix) | Exact and within gates (scalar / suffix) |
|---|---:|---:|---:|
| parser | 8,192 / 8,192 | 270.7 / 310.9 | 0/8 / 0/8 |
| router | 2,161 / 2,161 | 299.2 / 299.6 | 0/8 / 2/8 |
| archive | 2,058 / 2,058 | 300.2 / 298.3 | 0/8 / 2/8 |
| optics | 2,640 / 2,640 | 292.6 / 294.9 | 0/8 / 0/8 |

All four qualifying suffix-enabled requests were two railway-planner and two archive-story responses. These finished before the 6,800-token activation point. The pass-count difference cannot be attributed to verified draft tokens on these requests.

## Independent output check on 32 public issues

The scalar server matched Transformers BF16 greedy SDPA on **4/32** outputs. Each input contained a real issue description and requested a diagnosis and regression test. The sample included 22 SymPy issues, six Matplotlib issues and four scikit-learn issues. The cap was 256 generated tokens. This checks decoder agreement. Task resolution would require running patches and tests. The per-request file records the first differing token in every disagreement. [Issues, metrics and reference](public-issues/) · [Pinned SWE-bench Lite source](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/tree/6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2)

Short issue responses arrived in clusters. 98.8% of consecutive ID timestamps were less than 1 ms apart, yet 32/32 requests had at least one pause above 54 ms. The median per-request **maximum** gap was 369.9 ms. A short response can meet the p99 gate while containing a long visible pause.

## Hardware variation and reproduction

The rented card reported a 310 W limit during an early check and 211 W at a later check. Continuous cap logging began after that change and subsequently recorded 211 to 310 W. Board power was sampled throughout the timed requests at nominal 200 ms intervals. A changing power cap, a single host/network path and eight repetitions per authored prompt limit timing comparisons. [Power samples](board-power.csv.gz) · [Later cap readings](power-limits.csv.gz)

The CLI can re-score the HTTP and energy logs without a GPU. The public-issue reference file contains IDs and text produced independently by Transformers. Regenerate the figure with plot.py and these tables with report.py from this directory. [Install, serve and reproduce](../../docs/replay-and-serve.md) · [8K remote traces](v011/) · [32 paired trials](diverse/) · [Single-command on-pod smoke](loopback-smoke/)

The pod ran approximately 27.8 minutes through termination, an estimated compute charge of $0.102 at the quoted rate. This includes provisioning, validation and reference generation. Runpod acknowledged deletion and a subsequent lookup returned 404. [Lease timing](lease.json)
