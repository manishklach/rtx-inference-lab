# v0.9.0 · Reusing remote connections at concurrency 100

**Two of twelve reused bursts met all four targets, versus zero of six fresh bursts.** Both successful bursts came from different sessions. Four sessions had no joint pass. This 310 W RTX 3090 can meet the targets over the remote path, but warm connections did not deliver them consistently.

| Connection state | Bursts | Output tok/s | Median TTFT ms | p99 TTFT ms | Client p99 gap ms | Worker p99 gap ms |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 6 | 3,588 | 665 | 668 | 50.42 | 13.57 |
| Reused | 12 | 3,676 | 644 | 683 | 39.76 | 13.70 |

Each value is a median of per-burst metrics. At the reused receiver, 11/12 bursts reached 3,500 tok/s, 9/12 stayed under a 54 ms gap, 5/12 reached median TTFT of at most 635 ms, and 2/12 reached p99 TTFT of at most 635 ms. The two joint passes were session 3, first reuse (3,696 tok/s; 26.20 ms gap; 595.84 ms at both TTFT percentiles), and session 4, second reuse (3,668 tok/s; 51.40 ms gap; 610.01 ms at both percentiles).

![Six remote sessions, each showing fresh, first reuse and second reuse against the four per-burst targets](warm-connections.png)

**Late prompt groups remained the largest observed first-token outliers.** In five of twelve reused bursts, the final upload group arrived more than 100 ms after the first. All five missed p99 TTFT. The widest spread was 965 ms, with 632 ms median TTFT and 1,419 ms p99 TTFT. Even timely groups were insufficient for a guarantee: in session 6 the two reused bursts had upload spreads below 17 ms and gaps below 23 ms, yet TTFT reached 660 and 680 ms. The worker-arrival clock begins only after the first complete upload frame reaches the worker. The first-token path still includes that initial transit, the worker prefill, and ordered delivery back to the client.

Idle time from the previous final token to the next upload ranged from 0.23 to 4.84 s. The twelve reused bursts are paired observations within six sessions, not twelve independent network paths. [Per-burst scoring](report.py) · [Validated traces](results/)

## What went wrong in the two v0.8.0 misses?

**Burst 1 missed smooth delivery.** All four 25-request uploads reached the worker within 19 ms. All 100 requests got their first token in one worker frame. The burst produced 8,646 IDs in 2.337 s (3,699 tok/s). The client p99 gap was 90.31 ms while the worker p99 was 13.15 ms. Two frames, 17 and 96, accounted for all gaps at or above the client p99 cutoff. The corresponding worker gaps had an 11.25 ms median. The delay accumulated downstream of the emission marker, which includes the write, network, reordering and client read. Samples on the primary stripe do not pinpoint which of those stages held each frame.

**Burst 2 missed throughput.** Three upload groups reached the worker within 5 ms. The fourth arrived at 325 ms, beyond the scheduler's 100 ms first-wave collection window. Only 75 requests appeared in the first output frame. Median/p99 TTFT rose to 785/896 ms. The burst produced 8,445 IDs in 2.489 s (3,393 tok/s) and the client p99 gap was 38.05 ms. Both fewer generated IDs and more elapsed time contributed to the throughput miss. Batch composition can change greedy EOS lengths in this fixture. The timestamps establish a late upload but do not establish why that connection was late. [Original paired traces](../v08/results/confirmation/)

## Protocol

Six independent sessions each run three consecutive real 100-request bursts from the remote Windows client on one Runpod Community RTX 3090. Each session opens four SSH upload lanes and twelve TLS return connections (six stripes with two copies each). Burst 1 is the fresh-connection control. Bursts 2 and 3 reuse the entire set and worker process. Every session starts with the same model warmup, separate 384-token prefix prime, and empty transport history. Position is fixed by the meaning of reuse. GPU, host and client process history can therefore contribute to the differences between positions.

The inherited admission policy, BF16 checkpoint, greedy decoding, prompt order, and seed match v0.8.0. Each burst submits 51,443 input IDs and checks for exactly 100 cache hits and 38,400 reused IDs. The worker resets the free-slot order, scheduling flag, counters, per-burst timing arrays and memory sampler between bursts. Only the shared prefix is eligible for cross-request KV reuse. Every generated token and the timestamp of its ordered delivery are retained. No prior output is replayed.

The client timer starts before prompt upload and ends on receipt of the last generated token. It excludes initial setup, handshakes, model warmup, and the collection of per-burst diagnostic trailers. Each TLS lane carries its trailer between bursts. The return readers drain these trailers before reuse, and the client records the actual last-token-to-next-start interval. These are warm benchmark connections with diagnostic traffic. A quiet production connection can behave differently. All thresholds are tested on the unrounded metrics of the same burst.

## Reproduce

Use the [RTX setup](../../docs/deploy.md) with the [v0.8 TLS staging instructions](../v08/README.md#reproduction). Copy this checkout's wire.py and tls_return.py onto the worker. Use a new session directory for each invocation.

~~~sh
for session in 1 2 3 4 5 6; do
  python experiments/v02/wire.py --host "$HOST" --port "$PORT" --key "$KEY" \
    --known-hosts "$KNOWN_HOSTS" --tls-port "$TLS_PORT" --return-copies 12 \
    --striped --mirror --sharded-upload --concurrency 100 --prefix-trial warm-on \
    --comparison-warmup --lanes 4 --group 4 --bucket-step 8 --policies wave-prefix \
    --connection-bursts 3 --out "experiments/v09/results/session-$session" || exit 1
done
python experiments/v09/report.py
python experiments/v09/plot.py
~~~

An initial setup pilot completed one fresh burst before a policy-index error interrupted the first reuse. Its trace is retained separately. The six-session comparison starts after correcting that error. [Raw traces](results/) · [Worker configuration](runtime.txt)
