"""Audit client traces and report medians across trials of each policy."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(directory):
    groups = defaultdict(list)
    for path in Path(directory).glob("binary-*.json"):
        run = json.loads(path.read_text())
        s = run["summary"]
        rows = run["records"]
        assert sorted(r["req_id"] for r in rows) == list(range(100))
        assert sum(r["prompt_len"] for r in rows) == s["input_tokens"] == 50530
        for row in rows:
            times = row["token_times"]
            assert len(times) == len(run["tokens"][row["req_id"]]) > 0
            assert row["arrival_time"] <= times[0] and sorted(times) == times
        assert sum(map(len, run["tokens"])) == s["output_tokens"]
        groups[run.get("policy","baseline")].append((
            s["output_throughput"], s["ttft_ms"]["p50"],
            s["ttft_ms"]["p99"], s["itl_ms"]["p99"]))
    for name, values in sorted(groups.items()):
        print(name, len(values), "trials;", sum(v[0] >= 3000 for v in values),
              "at 3K;", *(round(median(col), 1) for col in zip(*values)))


if __name__ == "__main__":
    summarize(sys.argv[1])
