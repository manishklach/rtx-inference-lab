"""Validate the four profiled upload/return combinations and summarize each."""
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/comparison"))
from compare import metrics
from profile_gaps import gap_stats
from rtx_benchmark import shared_prefix_dataset

rows = shared_prefix_dataset(100, 384, 128, 128, .8, 0)
folder = Path(__file__).parent / "results/factorial"
print("upload return tok/s p50_TTFT p99_TTFT client_gap worker_gap worker_gap_at_client_tail arrival_span_ms mixed_steps")
for policy in ("wave-fifo", "wave-prefix"):
    for channel in ("pipe", "pty"):
        values = []
        for block in range(1, 5):
            path = folder / f"block-{block:02}" / f"{policy}-{channel}" / "binary-burst-1.json"
            d = json.loads(path.read_text())
            if (d["policy"] != policy or bool(d.get("interactive_return")) != (channel == "pty")
                    or d["cache_stats"]["reused_tokens"] != 38400):
                raise ValueError(f"Unexpected configuration in {path}")
            speed, ttft, tail, gap, _ = metrics(d, rows)
            _, worker, matched, _ = gap_stats(d)
            mixed = sum(step[0] == "mixed" for step in d["cache_stats"]["step_profile"])
            values.append([speed, ttft, tail, gap, worker, matched, d["worker_arrival_span_s"]*1000, mixed])
        print(policy, channel, *(round(median(col), 2) for col in zip(*values)))
