"""Summarize burst tail latency and the lengths of the five latest prompts."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def analyze(directory):
    groups = defaultdict(list)
    for path in Path(directory).glob("binary-burst-*.json"):
        data = json.loads(path.read_text())
        rows = data["records"]
        summary = data["summary"]
        assert sorted(r["req_id"] for r in rows) == list(range(100))
        assert sum(r["prompt_len"] for r in rows) == 50530
        assert sum(len(r["token_times"]) for r in rows) == summary["output_tokens"]
        late = sorted(rows, key=lambda r: r["token_times"][0] - r["arrival_time"])[-5:]
        groups[data["policy"]].append((
            summary["output_throughput"], summary["ttft_ms"]["p50"],
            summary["ttft_ms"]["p99"], summary["itl_ms"]["p99"],
            median(r["prompt_len"] for r in late)))
    print("policy trials output_tok/s p50_TTFT_ms p99_TTFT_ms p99_gap_ms late5_prompt_len")
    for name, runs in sorted(groups.items()):
        print(name, len(runs), *(round(median(col), 2) for col in zip(*runs)))


if __name__ == "__main__":
    analyze(sys.argv[1])
