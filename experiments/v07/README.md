# v0.7.0 experiment: where primed streams pause

On the v0.6.0 Community RTX 3090 (310 W), large initial prefill with a primed prefix had a 105.79 ms client p99 inter-token gap at 3,555.5 output tok/s. vLLM measured 54.18 ms in that session. This experiment uses one Secure Cloud RTX 3090 (350 W, driver 595.112.07). The matched control on this pod is the basis for the improvement claim. vLLM supplies a historical target.

## Matched confirmation

Each cell is the median of six fresh-worker bursts. All six orderings of the three configurations ran, following disjoint warmup and priming. The workload is the same 100 simultaneous BF16 Qwen3-0.6B requests, 51,443 input IDs, 384-token common prefix and greedy EOS. Cache-on restores 38,400 input tokens per burst. Throughput counts actual delivered IDs. Profiling was off throughout confirmation.

| Primed condition | Output tok/s | Median TTFT ms | p99 TTFT ms | p99 gap ms | Generated IDs |
|---|---:|---:|---:|---:|---:|
| Large initial prefill, cache off | 2,971 | 861 | 1,856 | 153 | 8,711 |
| Large initial prefill, cache on | 3,696 | 732 | 865 | 69 | 8,876 |
| Cache on, lane prefix references and raw PTY return | 3,846 | 635 | 635 | 34 | 8,646 |

Every candidate burst exceeded 3,500 tok/s. Five of six also had a p99 gap below 54 ms. The remaining burst measured 92 ms. The candidate beat the matched cache-on control on p99 TTFT in all six blocks. With all first tokens in one client frame, median and p99 TTFT coincide. A change in generated lengths is possible when GPU batch composition changes. [All confirmation traces](results/confirmation/)

## Changes tested

The first upload group on each of four lanes seeds a lane-local dictionary from its literal prompt. Later four-request groups whose first 384 IDs all match can carry just a reference marker and packed suffixes. The worker reconstructs every request before admission. A mismatch or a short prompt uses the literal path. On this burst, upload frames including their length headers total 43,925 bytes instead of 116,480. The full input is supplied by the client in both conditions. Cached GPU KV restoration and lossless wire compression are independent.

The candidate also uses the existing raw SSH PTY return option. Token IDs and completion flags are returned after each engine step, and receipt time is recorded at the remote client. No artificial token timestamps or client playout buffer are used. The large-prefill scheduler, model and KV-cache implementation are unchanged.

## Profiling method

Each profiled step records compute completion time and request IDs before writing the frame. For each request, the analyzer pairs successive worker emission intervals with the same token pairs at client receipt. Interval comparisons need no clock synchronization. The difference includes buffering, transit and client delivery. The traces cannot isolate each network or OS component.

In the initial baseline replay the client p99 gap was 111 ms and worker p99 was 67 ms. Among token pairs in the client's slowest 1%, the median worker emission interval was 10 ms. Five mixed prefill/decode steps interrupted existing streams as more uploads arrived. Frame padding and alternate return routes produced variable results during screening. One exploratory startup collided with another worker and exhausted GPU memory; it produced no measured candidate trace. Pilot results are separate from confirmation.

### Separating upload and return effects

Four additional balanced blocks crossed both upload codecs with both return channels. Each cell is the median of four instrumented bursts. Arrival span is the time between the worker receiving its first and last prompt group. Worker gap uses compute completion timestamps.

| Upload | Return | Arrival span ms | Mixed steps | Worker p99 gap ms | Client p99 gap ms | Output tok/s |
|---|---|---:|---:|---:|---:|---:|
| Literal | Pipe | 326 | 4 | 68 | 66 | 3,683 |
| Literal | PTY | 338 | 4 | 67 | 77 | 3,671 |
| Prefix references | Pipe | 28 | 0 | 13 | 106 | 3,877 |
| Prefix references | PTY | 45 | 0 | 13 | 66 | 3,840 |

Prefix references let the worker admit the shared burst together, eliminating the median four later mixed steps and reducing its p99 emission gap to 13 ms with either return channel. With prefix references, changing the return channel reduced client p99 from 106 to 66 ms in these profiled blocks. On literal uploads the same switch gave no improvement. In the combined profiled condition the worker gap for the client's slowest 1% of token pairs had an 11 ms median. The 66 ms profiled client result and 34 ms unprofiled confirmation show that beating 54 ms depends on the run. [All sixteen profiles](results/factorial/)

A final untimed-setup smoke check of the committed codec path delivered 3,900 tok/s with 636 ms TTFT but a 159 ms p99 gap. It is outside the six-block confirmation and further illustrates remote delivery variance. [Final smoke trace](results/final-smoke/binary-burst-1.json)

## Reproduce

Use the v0.6.0 shared-prefix environment and worker layout. Upload this branch's wire.py and burst_policy.py into /tmp. Run the local codec regression, six-block confirmation, and saved-trace reports from the repository root.

    python -m unittest discover -s tests -p test_prefix_wire.py
    python experiments/v07/confirm.py --candidate wave-prefix --interactive-return --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --out results/v07
    python experiments/v07/confirm.py --candidate wave-prefix --interactive-return --report --out experiments/v07/results/confirmation
    python experiments/v07/report_factorial.py

For instrumented runs add --profile-steps to the wire.py command, keeping --prefix-trial warm-on --comparison-warmup --lanes 4 --group 4 --bucket-step 8. Compare wave-fifo and wave-prefix with and without --interactive-return. [GPU environment](environment/runtime.txt) · [Original experiment](../comparison/results/rtx3090-shared/README.md)
