"""Match consecutive received and emitted tokens and score complete remote bursts."""
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"v08"))
from confirm import summary


def archived_clock_report():
    spec = importlib.util.spec_from_file_location("upload_metrics", HERE.parent/"upload/report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(path):
    speed, p50, p99, gap, worker_gap, matched = summary(path)
    d = json.loads(path.read_text())
    c = d["cache_stats"]
    if not (d["redundant_upload"] and d["mirror"] and d["striped"] and d["return_copies"] == 12
            and c["requests"] == 100 and len(c["request_arrivals"]) == 100):
        raise ValueError(f"Unexpected workload: {path}")
    emitted = {}
    for t, ids in c["emission_steps"]:
        for rid in ids:
            emitted.setdefault(rid, t)
    first = 1000*median(emitted.values())
    path_ms = 1000*median(r["token_times"][0]-emitted[r["req_id"]] for r in d["records"])
    return (speed,p50,p99,gap,worker_gap,matched,first,path_ms,d["worker_upload_spread_ms"],
            speed>=3500 and gap<54 and max(p50,p99)<=635)


def main():
    print("trace, tok/s, median TTFT, p99 TTFT, client p99 gap, worker p99 gap,"
          " worker median at client tail, median worker time to first emission, median matched first-token residual,"
          " ingress spread, joint pass (durations in ms)")
    archived = archived_clock_report()
    for p in sorted((HERE.parent/"upload/results").glob("*/copies/*.json")):
        row = evaluate(p)
        if not p.stem.endswith("-1") and not row[-1]:
            print(p.parent.parent.name,p.stem,*(round(x,2) for x in row))
            spread, *_, lo, hi = archived.score(p)
            first_lo, first_hi = lo-spread, hi-spread
            print("  submit to first upload [ms]", round(first_lo,1), round(first_hi,1),
                  "first worker emission to ordered receipt [ms]",
                  round(max(0,row[7]-first_hi),1), round(row[7]-first_lo,1))
    for mode in ("control","candidate"):
        runs = []
        for p in sorted((HERE/"results").glob(f"block-*/{mode}/*.json")):
            row = evaluate(p)
            d = json.loads(p.read_text())
            if any(bool(d.get(key)) != (mode == "candidate") for key in ("previous_frame", "indexed_prefill")):
                raise ValueError(f"Wrong transport: {p}")
            if p.stem.endswith("-1"):
                continue
            runs.append(row)
            print(p.parent.parent.name,mode,p.stem,*(round(x,2) for x in row))
        if runs:
            print(mode,len(runs),"medians",*(round(median(c),2) for c in list(zip(*runs))[:-1]))
            print("passes: throughput, median TTFT, p99 TTFT, gap, joint",
                  sum(r[0]>=3500 for r in runs),sum(r[1]<=635 for r in runs),
                  sum(r[2]<=635 for r in runs),sum(r[3]<54 for r in runs),sum(r[-1] for r in runs))
            timely = [row for row in runs if row[8] <= 100]
            print("within 100 ms upload window:",len(timely),"joint passes among those:",
                  sum(r[-1] for r in timely))

if __name__ == "__main__":
    main()
