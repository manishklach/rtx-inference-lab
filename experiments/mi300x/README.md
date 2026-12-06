# vLLM transport on AMD Instinct MI300X

Four balanced blocks on one Runpod Secure MI300X OAM in EU-RO-1 compared literal 18-bit uploads and per-lane exact prefix references with standard SSH pipe and raw PTY returns. Each condition ran once at each position in the trial order. The 100 simultaneous requests carried 51,443 input IDs with a shared 384-token prefix. A fresh vLLM worker ran a disjoint warmup, cleared the prefix cache, then processed a distinct priming request before each measured burst. All conditions used BF16 Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca and greedy EOS. All 16 traces reported 100 cache hits and 38,400 cached input IDs.

| Upload / return | Client tok/s | Client TTFT p50 / p99 ms | Client p99 gap ms | Worker tok/s | Worker TTFT p50 / p99 ms | Worker p99 gap ms |
|---|---:|---:|---:|---:|---:|---:|
| Literal / pipe | 6,067 | 477 / 633 | 65 | 7,143 | 229 / 388 | 20.3 |
| Prefix / pipe | 6,041 | 391 / 459 | 95 | 8,045 | 145 / 212 | 18.4 |
| Literal / PTY | 5,995 | 614 / 639 | 142 | 7,459 | 272 / 327 | 21.4 |
| Prefix / PTY | 6,579 | 399 / 461 | 48 | 8,070 | 157 / 220 | 18.4 |

Each cell is the median of four per-burst statistics. Worker time starts at receipt of the first complete upload frame and ends immediately before the final token frame is written. Client time starts before packing prompts and ends at receipt of the final output token. Both TTFT distributions use the shared burst origin on their respective clocks. Each gap is between consecutive receipts or emissions within one request. Coalesced tokens share a timestamp. Output throughput counts actual generated IDs, which vary with batching and EOS.

The worker benefited from prefix references with either return channel. At the client, prefix plus PTY delivered 8.4% more tok/s than literal plus pipe and lowered the p99 gap from 65 to 48 ms. Prefix plus pipe had the earliest median and p99 first-token arrivals but a 95 ms p99 gap. This workload shows an interaction between the upload codec and return path. It does not isolate which component of the SSH or network path accounts for the remaining delays.

## Reproduction

Use one SSH-accessible MI300X and the measured image rocm/vllm:rocm7.0.0_vllm_0.11.1_20251103. The installed build reports vLLM 0.11.1rc2.dev141+g38f225c2a. Install the pinned model snapshot in the remote user's Hugging Face cache before running. Make /tmp/final the worker working directory and point /tmp/vllm-venv/bin/python at the image Python. Copy rtx_benchmark.py, experiments/v03/burst_policy.py, experiments/v02/wire.py and experiments/comparison/peak_vram.py into /tmp. Copy experiments/comparison/worker.py to /tmp/comparison_worker.py. From the client repository root run:

    python experiments/mi300x/transport.py --host USER@HOST --port PORT --key KEY --known-hosts HOSTS --blocks 4 --out results/my-mi300x
    python experiments/mi300x/transport.py --report --blocks 4 --out experiments/mi300x/results

[All 16 client and worker traces](results/) ? [Runtime environment](environment/runtime.txt)
