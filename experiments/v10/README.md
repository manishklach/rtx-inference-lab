# v0.10.0 · Profiling the seven warm client misses

**Four of twelve warm candidate bursts met all four client targets, versus two of twelve for the same-pod control.** Ten cleared throughput and ten cleared the gap limit. Five met median TTFT; only four met p99 TTFT. All four of those passed everything. A 635.65 ms first-token wait counted as a miss.

| Same-pod treatment | Warm bursts | Output tok/s | Median TTFT ms | p99 TTFT ms | Client p99 gap ms | Worker p99 gap ms | Joint passes |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0.9 redundant uploads | 12 | 3,693 | 692 | 758 | 58.0 | 13.1 | 2 |
| Indexed prefill and additional return-frame copies | 12 | 3,679 | 639 | 702 | 36.9 | 13.5 | 4 |

These are medians of per-burst measurements. Four of seven candidate bursts with arrivals inside the worker's 100 ms window passed everything. The other three timely bursts all missed TTFT, including one with 296 ms from first worker arrival to emission and another 426 ms on the rest of the client path. All five candidate bursts with late uploads missed p99 TTFT. Both gap misses in this new candidate sample also had late arrivals and elevated worker p99 gaps (about 33 ms). The v0.9 study's 12/12 timely uploads were specific to that run. On this pod, the control and candidate each saw **7/12** timely uploads. The 310 W historical control is useful for diagnosis; efficacy is compared within the new 330 W pod.

![Per-burst client throughput, gap and both TTFT percentiles](warm-delivery.png)

An isolated worker check alternated the two prefill implementations on identical slots, with all 100 prompts already admitted. Across eight paired measurements, median time through first-token computation fell from **275.3 to 259.4 ms**. Indexed prefill was faster in every pair, with a median paired saving of **16.1 ms** and matching first-token IDs throughout. This isolates the compute change. The remote comparison tests the two changes together and does not isolate the return protocol on its own. [Raw paired prefill timings](prefill-timing.json) · [Remote traces](results/)

## Where the time went

These are the seven warm bursts that missed one or more client targets in the v0.9.0 redundant-upload experiment. Each cleared 3,500 output tok/s and admitted all 100 requests into its first worker output frame. Median and p99 client TTFT were equal in each of these bursts. Times are in milliseconds.

| Block / burst | Missed target | Upload spread | First worker emission | Remaining TTFT | Client TTFT | Client p99 gap | Worker p99 gap |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 / 3 | TTFT and gap | 20.6 | 301.7 | 378.7 | 680.3 | 58.1 | 13.1 |
| 3 / 3 | TTFT | 12.5 | 294.1 | 397.7 | 691.8 | 29.0 | 13.1 |
| 4 / 2 | Gap | 1.9 | 284.9 | 323.7 | 608.6 | 65.8 | 13.4 |
| 4 / 3 | TTFT | 9.6 | 280.5 | 357.5 | 638.0 | 30.2 | 13.4 |
| 5 / 2 | TTFT and gap | 18.7 | 300.9 | 408.0 | 708.9 | 62.3 | 13.3 |
| 5 / 3 | Gap | 9.2 | 289.7 | 292.3 | 582.1 | 57.5 | 13.3 |
| 6 / 3 | TTFT | 13.3 | 285.5 | 392.0 | 677.5 | 24.6 | 13.2 |

The worker timer starts at receipt of the first complete prompt group. Its first emission includes admission, prefill and framing. Subtracting that interval from client TTFT leaves the time from submission to the first worker arrival plus the time from worker emission to ordered client release. The clocks need no synchronization to subtract durations, but the residual cannot distinguish upload from return transit. Across the four streaming misses, the median worker interval for the same token pairs in the client's slowest 1% was 11.2–11.5 ms. This localizes much of those pauses downstream of the worker emission marker. [Archived traces](../upload/results/) · [Reproduce the seven profiles](report.py)

The original upload study also saved clock calibrations. Combining those bounds with the first worker emission estimates both parts separately. In block 3, burst 3, submission to first upload took an estimated 111–200 ms and first worker emission to ordered receipt took 198–286 ms. The worker interval between them was 294 ms. For block 6, burst 3, the corresponding estimates were 110–193 ms, 286 ms on the worker, and 199–282 ms on return. The upper and lower bounds within a burst are coupled because they use the same clock offset. The report prints the intervals for all seven.

![Time to first token and client versus worker gaps for each historical miss](seven-misses.png)

## Candidate

1. During cached prefill, build one linear index per key/value position and use it to gather both tensors at each layer. This retains the same attention computation. A full GPU check under identical scheduling matched **100/100 greedy sequences, 8,719 output IDs**, against the existing gather. An exploratory paged-attention path matched only 64/100 sequences and was excluded from the benchmark. [GPU preflight](indexed-check.json) · [Rejected trial](rejected-paged-check.json)
2. Send the first computed output frame across every established TLS return connection. Subsequently, each regular striped frame also carries a copy of the preceding frame. The receiver can fill a missing frame from the next stripe and continues to timestamp at actual in-order release. This adds return traffic; the request timers include its effects. A regression test checks that two consecutive bursts deliver each frame once, in order.

## Paired protocol

One 330 W Runpod Community RTX 3090, BF16 Qwen3-0.6B, the same seed-0 burst of 100 concurrent requests, the same 384-token prefix, redundant prompt uploads, four SSH lanes and twelve TLS return sockets. Every trace is checked against 51,443 input IDs, 100 hits and 38,400 reused IDs. The previous upload study ran on a 310 W 3090. The baseline for the new treatment is the control on the current pod.

The six blocks alternate control/candidate order. Each condition opens new connections and runs three real bursts. The first establishes transport history. The next two are the scored warm observations. Each burst must independently reach 3,500 tok/s, a client p99 gap below 54 ms, and median and p99 TTFT no higher than 635 ms. The two changes are tested as a combined treatment.

## Reproduce

Follow the [v0.9 setup](../v09/README.md#reproduce) and stage the [redundant upload helper](../upload/upload_groups.py) under /tmp on the worker. Copy this branch's qwen_compact.py, wire.py and tls_return.py in place of the v0.9 versions. Both trial commands use the v0.9 three-burst options with --redundant-upload and --upload-probe. Add --indexed-prefill and --previous-frame together for the candidate. Save under results/block-N/control or results/block-N/candidate. Run report.py and plot.py locally. [Worker configuration](runtime.txt)
