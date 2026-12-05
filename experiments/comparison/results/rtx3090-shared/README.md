# Shared-prefix burst on one RTX 3090

Eight balanced blocks covered four engines and four cache conditions. All 128 client traces passed validation. Each burst submitted the same 100 requests and 51,443 prompt tokens to one warmed BF16 Qwen3-0.6B engine on the same Community RTX 3090 (310 W limit). Each value below is the median of eight per-burst statistics. The four lanes carried every prompt token even on a cache hit.

| Engine or policy | Condition | Requests with a hit | Input IDs reused | Output tok/s | Median TTFT ms | p99 TTFT ms | p99 inter-token gap ms | Peak device MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mix4096-upload | cold-off | 0.0% | 0.0% | 2828.81 | 851.61 | 1416.56 | 90.25 | 17392.94 |
| mix4096-upload | cold-on | 99.0% | 73.9% | 3533.43 | 749.58 | 844.79 | 91.93 | 17457.94 |
| mix4096-upload | primed-off | 0.0% | 0.0% | 2822.46 | 860.72 | 1419.22 | 99.23 | 17392.94 |
| mix4096-upload | primed-on | 100.0% | 74.65% | 3533.7 | 770.36 | 1001.04 | 125.2 | 17460.94 |
| wave-fifo | cold-off | 0.0% | 0.0% | 2825.17 | 959.64 | 1489.55 | 107.24 | 21186.94 |
| wave-fifo | cold-on | 99.0% | 73.9% | 3436.06 | 791.07 | 901.47 | 79.8 | 21188.94 |
| wave-fifo | primed-off | 0.0% | 0.0% | 2857.91 | 886.29 | 1431.14 | 67.98 | 21188.94 |
| wave-fifo | primed-on | 100.0% | 74.65% | 3555.5 | 656.27 | 911.75 | 105.79 | 21188.94 |
| vllm | cold-off | 0.0% | 0.0% | 2490.25 | 940.59 | 1605.2 | 64.53 | 22862.94 |
| vllm | cold-on | 99.0% | 73.9% | 3138.3 | 723.8 | 877.28 | 82.44 | 22862.94 |
| vllm | primed-off | 0.0% | 0.0% | 2479.45 | 946.44 | 1620.9 | 60.44 | 22862.94 |
| vllm | primed-on | 100.0% | 74.65% | 3103.08 | 728.24 | 869.05 | 54.18 | 22862.94 |
| sglang | cold-off | 0.0% | 0.0% | 1592.81 | 920.4 | 1435.79 | 161.98 | 21416.5 |
| sglang | cold-on | 92.0% | 68.67% | 1909.46 | 684.05 | 891.83 | 125.02 | 21422.5 |
| sglang | primed-off | 0.0% | 0.0% | 1638.72 | 901.46 | 1435.3 | 174.89 | 21415.5 |
| sglang | primed-on | 100.0% | 74.65% | 1916.01 | 712.59 | 839.2 | 102.76 | 21429.5 |

All four engines improved throughput and p99 TTFT with caching. With a primed prefix, all four restored 74.65% of input tokens. Large initial prefill delivered 3,556 tok/s and 656 ms median TTFT. vLLM had the shortest primed cache-on p99 gap (54 ms), while SGLang had the shortest primed cache-on p99 TTFT (839 ms). These rankings describe this workload and these runtime versions. Client receipt times include transport and can coalesce. Greedy output lengths vary across runs.

Peak device memory includes reservations. The 10 ms NVML sampling interval can miss shorter peaks. The lab shortest-first configuration added about 65 MiB cold and 68 MiB primed. Median vLLM peak stayed at 22,863 MiB across conditions.

During collection, failed SSH setup and checkpoint lookup attempts were retried on the same pod. Subsequent workers loaded the identical pinned snapshot from local disk. Startup and priming are outside the timer. Every numbered block contains all sixteen completed traces. [Protocol and reproduction instructions](../../README.md#four-engine-shared-prefix-comparison)
