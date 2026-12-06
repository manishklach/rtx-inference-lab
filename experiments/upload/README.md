# Late prompt groups on the remote RTX 3090

**Redundant uploads delivered all 100 prompts within the worker's 100 ms window in 12/12 warm bursts. Five of twelve met every client target in the same burst.** The single-copy control also recorded five joint passes. Each treatment has 12 warm observations across six sessions on one 310 W RTX 3090. The 12 additional session-opening bursts are archived separately by burst position.

| Warm upload | Worker spread median / max ms | Within worker window | Output tok/s | Median / p99 TTFT ms | Client p99 gap ms | Joint passes |
|---|---:|---:|---:|---:|---:|---:|
| Single copy | 21.22 / 1,338.23 | 9/12 | 3,764 | 616 / 628 | 26.85 | 5/12 |
| Two copies | 10.38 / 20.61 | 12/12 | 3,760 | 622 / 622 | 32.65 | 5/12 |

Throughput, TTFT and inter-token gap columns are medians of per-burst metrics. The redundant protocol doubled framed prompt traffic and eliminated every observed late group. It put all 100 requests in the first worker output frame every time. All twelve cleared throughput, seven met both TTFT limits and eight met the gap limit. These passes overlapped in only five bursts. In block 4, first reuse, uploads arrived just 1.90 ms apart and both TTFT percentiles were 609 ms, but the client p99 gap was 65.84 ms. In block 3, second reuse, the gap was 28.95 ms while TTFT was 692 ms.

![Measured upload spread, throughput, p99 token gap and p99 TTFT for all warm bursts](upload-delivery.png)

**From client submission**, the estimated lower bound on last prompt arrival exceeded 100 ms in eleven redundant bursts. The remaining interval crossed the threshold (84–217 ms). No redundant burst could be confirmed within 100 ms on this absolute clock. In the control, ten were over and two unresolved.

![Per-burst bounds on one-way arrival from the start of client submission](one-way-arrival.png)

## What counts as on time?

A 100-request burst has two distinct upload measurements. **Worker arrival spread** starts when the worker reads the first complete group and ends when it has read a usable copy of every group. The scheduler's 100 ms collection window uses this boundary. **Submit to last upload** starts before client-side encoding and includes the trip to the worker. Measuring only the spread can hide a long wait before the first group arrives.

The client and worker have independent monotonic clocks. Four timestamp exchanges per session bound their offset without assuming symmetric transit. Periodic public NTP samples at each endpoint further bound the one-way measurement. The calculation allows 500 ppm of drift per endpoint, includes the NTP server's advertised upstream uncertainty, and intersects the NTP and SSH intervals. Results that straddle 100 ms are unresolved. These estimates depend on the accuracy of the time sources. Worker spread and client throughput, TTFT and gaps each use a single clock. They need no offset estimate.

## Matched experiment

Each block runs a control session and a redundant-upload session on the same pod. The order alternates by block. The worker and transport connections start fresh for each session. One complete burst establishes history on all connections, followed by two scored warm bursts. All three are archived. The client sends the same primed Qwen3-0.6B fixture with 100 simultaneous requests, 51,443 input tokens and a shared 384-token prefix. The twelve TLS return connections, scheduler, priming, precision and greedy decoding match the [warm-connection experiment](../v09/README.md).

- **Control.** Four independent SSH lanes each send one group of 25 prompts.
- **Redundant upload.** Each lane sends its own group followed by a copy of the next group. Three healthy lanes collectively carry all 100 prompts. The first copy wins, and a burst sequence number prevents late copies from entering the next burst. The client encodes the groups after the timer starts. Total framed application payload rises from 33,428 to 66,896 bytes per burst, before SSH and TCP overhead.
- **Scoring.** Each scored trace must contain all 100 request IDs, all generated token timestamps, 100 cache hits and 38,400 reused input IDs. A joint pass requires a worker spread at most 100 ms, throughput at least 3,500 output tok/s, p99 gap strictly below 54 ms, and both p50 and p99 TTFT at most 635 ms. The absolute submission deadline is reported separately.

## Reproduction

Stage the [v0.9 worker and pinned model](../v09/README.md#reproduce), plus this directory's upload_groups.py in /tmp on the worker. Run the same three-burst v0.9 command with --upload-probe for the control, and add --redundant-upload for the candidate. Save each session under results/block-N/control or results/block-N/copies. To reproduce the optional UTC check, run clock_check.py periodically on each endpoint, save its JSON samples with the endpoint name, and rerun report.py. The report falls back to the direct timestamp exchanges if NTP samples are unavailable.
