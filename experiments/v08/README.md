# v0.8.0 investigation: why the remote stream pauses

At concurrency 100, a client receives many token IDs in each frame. A delayed frame can create a long gap for dozens of requests simultaneously, followed by frames that arrive almost together. A burst can therefore sustain thousands of tokens per second while individuals see noticeable pauses.

## Where the historical 227 ms came from

For each request we matched token *n* and *n+1* in the worker emission log to those same two tokens on the client. The intervals compare durations on independent monotonic clocks. They require no clock synchronization.

| Archived burst | Client p99 gap (ms) | Worker p99 gap (ms) | Median worker gap for the client's slowest 1% (ms) |
|---|---:|---:|---:|
| 1 | 179 | 13 | 11.1 |
| 2 | 409 | 13 | 11.1 |
| 3 | 245 | 20 | 10.6 |
| 4 | 208 | 73 | 10.8 |

The published 227 ms and 16 ms are medians of four burst p99s. Much of the delay accumulated after the worker's emission timestamp, which is taken immediately before writing the frame. That interval includes sender blocking, network transport, and client reads. [Archived traces](../concurrency/results/)

## What the sender could see

On a new 310 W Runpod RTX 3090, we sampled Linux TCP_INFO immediately before each direct TLS write. On two single-socket compact trials the eleventh frame reached the client after **254 ms** and **358 ms**. At that frame the sender had **10 unacknowledged segments in a 10-segment congestion window**. Smoothed RTT was 319 and 313 ms, respectively, and the sampled retransmission counter stayed at zero. The following frame arrived within 0.1 ms in both runs. A full send window and a long ACK round trip can bunch up output even when the GPU emits on time. The older SSH traces lack TCP counters, so they identify the stage of the original delay but cannot identify its exact TCP mechanism.

## Workload and measurement

Every trace uses BF16 Qwen3-0.6B, 100 simultaneous seed-0 requests, greedy generation, the wave-prefix policy, and a separate warmup and priming request. We check 51,443 input IDs, 100 cache hits, 38,400 reused IDs, valid token lengths and EOS, ordered client timestamps, and matching worker/client event counts. Timers include upload through receipt of the last output ID. Connection setup and warmup precede the burst. TTFT is measured from the common arrival time. The client timestamps a striped frame when it can release it in order. The gap statistic pools consecutive gaps within each request. Setup cost, especially for 12 TLS connections, would be additional for a cold client.

The paired comparison alternates the order of the original four-upload-lane SSH PTY and a candidate with four independent shared-prefix upload groups and six striped TLS return connections, each with a duplicate. The first complete copy of each frame is usable once all preceding frames have arrived. This treatment changes both prompt packaging and the return path. The remote client runs on Windows. The placement check uses a Linux client inside the worker pod and the original SSH PTY, including the four upload connections.

## Remote paired confirmation

Each table entry is the median of four burst-level metrics. Each run had a fresh worker and new connections.

| Remote configuration | Output tok/s | p50 TTFT (ms) | p99 TTFT (ms) | Client p99 gap (ms) | Worker p99 gap (ms) |
|---|---:|---:|---:|---:|---:|
| Original SSH PTY | 3,728 | 739 | 739 | 193 | 13 |
| Six striped returns with two copies per stripe | 3,655 | 700 | 700 | 46 | 13 |

The candidate reduced the median client p99 gap by 76% at a 2% aggregate throughput cost. In order, the candidate bursts measured **90, 38, 24, and 53 ms** with **3,699, 3,393, 3,656, and 3,654 tok/s**. Three passed the gap target and three passed throughput, but only **two of four passed both in the same burst**. None also kept both TTFT percentiles at or below the published 635 ms. Relative to each same-pod control the candidate improved both first-token percentiles in one of four blocks. This experiment gives no basis for promising a remote-client latency floor.

## What changed with a client on the GPU pod

The original PTY implementation passed all three thresholds in **six of six** runs over SSH loopback. Medians were **4,481 output tok/s**, **286 ms p50 and p99 TTFT**, **12.97 ms client p99 gap** and **12.98 ms worker p99 gap**. Per-burst client gaps ranged from 12.86 to 13.06 ms. The same GPU can therefore stream this workload smoothly to a nearby consumer. Moving the receiver also changes its OS and host load, and these numbers exclude any onward delivery to a remote end user. [Placement traces](results/loopback/)

## Exploratory trials

| Change | Complete bursts | Client p99 gap (ms) | End-to-end output tok/s |
|---|---:|---|---|
| Single direct TLS return | 1 | 213 | 3,445 |
| One compressed upload, PTY | 2 | 209–230 | 2,917–3,026 |
| One compressed upload, TLS | 2 | 181–327 | 1,726–2,775 |
| Three copies of each return frame | 3 | 116–277 | 2,918–3,221 |
| Coalesce completed frames using estimated RTT and congestion window | 3 | 44–105 | 3,698–3,747 |
| Four striped returns plus four independent uploads | 2 | 32, 53 | 3,452, 3,567 |
| Eight striped returns plus four independent uploads | 1 | 64 | 3,727 |

A second eight-stripe screen ended with an unexpected event frame and produced no valid trace. It counts as a failed attempt. These screens informed the candidate selection. One four-stripe trial passed both throughput and gap thresholds, with a 692 ms first-token wait. The earlier v0.7 confirmation reported 635 ms p50 and p99 TTFT. Comparing that absolute target with a paired contemporary control distinguishes first-token gains from changes in client location or network conditions.

## Reproduction

Use the [deployment guide](../../docs/deploy.md) to stage the worker and checkpoint. Copy the current wire.py, burst_policy.py, and tls_return.py from this branch into the worker's /tmp directory. For TLS experiments expose worker TCP port 8123 and pass its mapped public port. The client obtains the temporary certificate and authentication secret over SSH.

```sh
python experiments/v08/confirm.py --host root@HOST --port SSH_PORT --key KEY --known-hosts HOSTS --tls-port MAPPED_PORT --candidate stripe12-mirror --blocks 4 --out my-results
python experiments/v08/confirm.py --report --candidate stripe12-mirror --blocks 4 --out experiments/v08/results/confirmation
python experiments/v08/report.py
```

[All raw traces](results/) · [GPU and software](runtime.txt)

For a placement check, run the following on the pod using a repository checkout, a loopback SSH key, and a pinned localhost host key. Keep each worker exclusive to one burst.

```sh
for i in 1 2 3 4 5 6; do
  python experiments/v02/wire.py --host root@127.0.0.1 --port 22 \
    --key "$BENCH_KEY" --known-hosts "$BENCH_HOSTS" --lanes 4 --group 4 \
    --bucket-step 8 --policies wave-prefix --prefix-trial warm-on \
    --comparison-warmup --concurrency 100 --interactive-return --out "loopback/block-$i"
done
```
