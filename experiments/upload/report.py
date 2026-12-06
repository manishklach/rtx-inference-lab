"""Score paired sessions. Each warm burst must independently meet every target."""
from functools import lru_cache
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v08"))
from confirm import summary


@lru_cache(maxsize=2)
def samples(endpoint):
    data = []
    for path in HERE.glob(f"{endpoint}-clock-*.json"):
        contents = path.read_text().strip()
        if contents:
            data.extend(json.loads(contents))
    return data


def utc_offset_bounds(endpoint, stamp):
    # Include drift between the event and each calibration in both bounds.
    offsets = []
    for sample in samples(endpoint):
        margin = .0005 * abs(sample["mono"] - stamp)
        offsets.append((sample["low"]-margin, sample["high"]+margin))
    if not offsets:
        return None
    lo = max(x for x, _ in offsets)
    hi = min(y for _, y in offsets)
    if lo > hi:
        raise ValueError("Clock calibrations disagree")
    return lo, hi


def score(path):
    speed, p50, p99, gap, _, _ = summary(path)
    d = json.loads(path.read_text())
    c = d["cache_stats"]
    arrivals = c["request_arrivals"]
    if (set(arrivals) != set(map(str,range(100))) or c["requests"] != 100
            or d["return_copies"] != 12 or not d["mirror"] or not d["striped"]
            or d["redundant_upload"] != (path.parent.name == "copies")):
        raise ValueError(f"Unexpected trace: {path}")
    span = d["worker_upload_spread_ms"]
    assert abs(span - 1000*(max(arrivals.values())-min(arrivals.values()))) < 1e-6
    low, high = d["submit_to_last_upload_ms_bounds"]
    # Reconstruct the client start from the unrounded upper bound and the
    # minimum feasible worker-minus-client offset on the SSH control channel.
    end = c["worker_clock_origin"] + max(arrivals.values())
    offset_low = max(a for a, _ in d["clock_probe_offsets_s"])
    start = end - offset_low - high/1000
    client, worker = utc_offset_bounds("client",start), utc_offset_bounds("worker",end)
    if client and worker:
        low = max(low, 1000*((end-start)+(worker[0]-client[1])))
        high = min(high, 1000*((end-start)+(worker[1]-client[0])))
    if high < low:
        raise ValueError("One-way timing bounds disagree")
    return span, speed, p50, p99, gap, low, high


def main():
    for mode in ("control","copies"):
        rows = []
        first_frames = []
        for path in sorted((HERE / "results").glob(f"*/{mode}/binary-burst-*.json")):
            if path.stem.endswith("-1"):
                score(path)
                continue
            row = score(path)
            print(path.parent.parent.name, mode, path.stem[-1], *(round(x,2) for x in row))
            rows.append(row)
            worker = json.loads(path.read_text())["cache_stats"]["emission_steps"][0]
            first_frames.append((worker[0]*1000, len(worker[1]), row[2]-worker[0]*1000))
        if rows:
            print(mode, "warm bursts", len(rows), "median spread, tok/s, p50/p99 TTFT, p99 gap, one-way bounds:",
                  *(round(median(col),2) for col in zip(*rows)))
            flags = [(s<=100, v>=3500, m<=635, t<=635, g<54) for s,v,m,t,g,_,_ in rows]
            print("individual passes and joint", *(sum(col) for col in zip(*flags)),sum(map(all,flags)))
            entire = [first for first in first_frames if first[1] == 100]
            print("100 requests in first output frame:", len(entire))
            if entire:
                print("such bursts, median worker time to first frame / remaining client TTFT (ms):",
                      round(median(x[0] for x in entire),2), round(median(x[2] for x in entire),2))
            print("submission to last upload: within, over, unresolved",
                  sum(r[6]<=100 for r in rows), sum(r[5]>100 for r in rows),
                  sum(r[5]<=100<r[6] for r in rows))

if __name__ == "__main__":
    main()
