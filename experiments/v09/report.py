"""Score each burst independently and match remote tail gaps to worker frames."""
from collections import Counter
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/v08"))
from confirm import summary


def profile(path):
    speed, p50, p99, gap, worker_gap, matched = summary(path)
    data = json.loads(path.read_text())
    stats = data["cache_stats"]
    worker_times = [[] for _ in data["records"]]
    for stamp, ids in stats["emission_steps"]:
        for rid in ids:
            worker_times[rid].append(stamp)
    first_path = []
    for row in data["records"]:
        first_path.append(1000 * (row["token_times"][0] - worker_times[row["req_id"]][0]))
    output = sum(map(len, data["tokens"]))
    elapsed = 1000 * output / speed
    # Each clock starts at its own boundary. Difference contains both ingress
    # before the first worker arrival and outbound delivery to this client.
    span = data["worker_span_s"] * 1000
    return (speed, p50, p99, gap, worker_gap, matched, output, elapsed,
            span, median(first_path), 1000 * data["worker_arrival_span_s"],
            speed >= 3500 and gap < 54 and max(p50,p99) <= 635)


def miss_detail(path):
    data = json.loads(path.read_text())
    stats = data["cache_stats"]
    rx = {row["req_id"]: iter(row["token_times"]) for row in data["records"]}
    previous = {}
    gaps = []
    for frame, (_, ids) in enumerate(stats["emission_steps"], start=1):
        for rid in ids:
            arrival = next(rx[rid])
            if rid in previous:
                gaps.append((arrival - previous[rid], frame))
            previous[rid] = arrival
    cutoff = np.percentile([gap for gap, _ in gaps], 99)
    frames = Counter(frame for gap, frame in gaps if gap >= cutoff)
    print("worker arrival time (rounded ms): request count",
          sorted(Counter(round(1000*v) for v in stats["request_arrivals"].values()).items()),
          "first-frame requests", len(stats["emission_steps"][0][1]),
          "client tail frames (one-based): gap count", frames.most_common(3))


def main():
    previous = ROOT / "experiments/v08/results/confirmation"
    print("burst: tok/s, TTFT p50/p99 ms, client/worker p99 and matched worker median ms,"
          " IDs, elapsed/worker span ms, median first-token path residual ms, ingress span ms, joint pass")
    for folder in sorted(previous.glob("*/stripe12-mirror")):
        path = next(folder.glob("*.json"))
        print(folder.parent.name, *(round(float(v), 2) for v in profile(path)))
        miss_detail(path)
    results = Path(__file__).resolve().parent / "results"
    groups = {"fresh": [], "reused": []}
    for path in sorted(results.glob("session-*/*.json")):
        values = profile(path)
        data = json.loads(path.read_text())
        pos = data["connection_burst"]
        if pos != int(path.stem.split("-")[-1]):
            raise ValueError(f"Wrong burst position: {path}")
        stats = data["cache_stats"]
        if (not data.get("mirror") or not data.get("striped") or not data.get("sharded_upload")
                or data.get("return_copies") != 12 or stats["requests"] != 100
                or len(stats["request_arrivals"]) != 100
                or len(stats["emission_steps"]) != len(stats["tcp_unacked_rtt_us_cwnd_retrans"])):
            raise ValueError(f"Wrong transport or accumulated telemetry: {path}")
        groups["fresh" if pos == 1 else "reused"].append(values)
        print(path.parent.name, pos, *(round(float(v), 2) for v in values))
    for name, runs in groups.items():
        if runs:
            print(name, len(runs), "median tok/s, TTFT p50/p99, client and worker p99 gaps:",
                  np.round(np.median(np.array(runs)[:,:5], axis=0), 2),
                  "joint passes:", sum(row[-1] for row in runs))
            print("Pass counts (speed, gap, p50 TTFT, p99 TTFT):",
                  sum(r[0] >= 3500 for r in runs), sum(r[3] < 54 for r in runs),
                  sum(r[1] <= 635 for r in runs), sum(r[2] <= 635 for r in runs))


if __name__ == "__main__":
    main()
