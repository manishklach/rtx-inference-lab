"""Match consecutive tokens across worker emission and remote client receipt."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

def gap_stats(trace):
    stats = trace["cache_stats"]
    by_request = defaultdict(list)
    for instant, ids in stats["emission_steps"]:
        for req_id in ids:
            by_request[req_id].append(instant)
    gaps = []
    for record in trace["records"]:
        rx = record["token_times"]
        tx = by_request[record["req_id"]]
        if len(tx) != len(rx):
            raise ValueError("Worker and client token counts differ")
        gaps.extend(zip(np.diff(rx) * 1000, np.diff(tx) * 1000))
    client, worker = np.array(gaps).T
    threshold = np.percentile(client, 99)
    tail = client >= threshold
    return threshold, np.percentile(worker, 99), median(worker[tail]), median(client[tail])


def profile(path):
    trace = json.loads(path.read_text())
    stats = trace["cache_stats"]
    print(path.parent.name, "client p99, worker p99, worker median for client tail,",
          "client median for client tail (ms):",
          *(round(x, 2) for x in gap_stats(trace)))
    for kind in sorted(set(row[0] for row in stats["step_profile"])):
        times = [row[2]*1000 for row in stats["step_profile"] if row[0] == kind]
        print(kind, "steps", len(times), "max compute ms", round(max(times),2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    for trace in parser.parse_args().traces:
        profile(trace)
