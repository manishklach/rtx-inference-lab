"""Replay the same corpus at four outstanding-request limits on one RTX worker."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/comparison"))
from compare import ORDERS
from rtx_benchmark import RequestRecord, percentile, shared_prefix_dataset

LEVELS = (1, 8, 16, 100)


def measure(records):
    end = max(r.token_times[-1] for r in records)
    start = min(r.arrival_time for r in records)
    gaps = [g for r in records for g in r.itls]
    streams = [r for r in records if r.output_len >= 2]
    rates = [((r.output_len-1)/(r.token_times[-1]-r.token_times[0])
              if r.token_times[-1] > r.token_times[0] else float("inf")) for r in streams]
    return (sum(r.output_len for r in records)/(end-start),
            len(gaps)/sum(gaps), statistics.median(rates),
            statistics.median(r.output_len/r.e2el for r in records),
            percentile(gaps,95)*1000, percentile(gaps,99)*1000)


def validate(d, level, rows):
    st = d["cache_stats"]
    if (d["concurrency"] != level or d["policy"] != "wave-prefix" or d["prefix_trial"] != "warm-on"
            or not d["interactive_return"] or st["reused_tokens"] != 38400
            or st["requests"] != 100 or st["prompt_tokens"] != 51443):
        raise ValueError("Unexpected configuration or cache accounting")
    client = [RequestRecord(**r) for r in d["records"]]
    if [r.req_id for r in client] != list(range(100)) or len(d["tokens"]) != 100:
        raise ValueError("Incomplete corpus")
    worker = [RequestRecord(r.req_id, r.prompt_len, st["request_arrivals"][str(r.req_id)]) for r in client]
    for instant, ids in st["emission_steps"]:
        for req_id in ids:
            worker[req_id].token_times.append(instant)
    events = []
    for req,c,w,ids in zip(rows,client,worker,d["tokens"]):
        if (not 0 < len(ids) <= req.max_tokens or c.prompt_len != len(req.prompt_ids)
                or any(t in (151643,151645) for t in ids[:-1])
                or (len(ids) < req.max_tokens and ids[-1] not in (151643,151645))):
            raise ValueError("Invalid prompt or generated sequence")
        for record in (c,w):
            ts = record.token_times
            if len(ts) != len(ids) or ts != sorted(ts) or ts[0] < record.arrival_time:
                raise ValueError("Invalid worker/client timing")
        events.extend([(c.arrival_time,1),(c.token_times[-1],-1)])
    live = peak = 0
    for _, delta in sorted(events):
        live += delta
        peak = max(peak,live)
    if peak != level or live:
        raise ValueError("Outstanding request count disagrees with replay")
    return measure(client), measure(worker)


def main():
    p = argparse.ArgumentParser()
    for flag in ("host","port","key","known-hosts"):
        p.add_argument("--"+flag)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--report",action="store_true")
    args = p.parse_args()
    results = {c:[] for c in LEVELS}
    rows = shared_prefix_dataset(100,384,128,128,.8,0)
    for block in range(args.blocks):
        for idx in ORDERS[block%4]:
            c = LEVELS[idx]
            folder = args.out / f"block-{block+1:02}" / f"c{c}"
            path = folder / "binary-burst-1.json"
            if not args.report and not path.exists():
                cmd = [sys.executable,str(ROOT/"experiments/v02/wire.py")]
                for flag in ("host","port","key","known_hosts"):
                    cmd.extend(["--"+flag.replace("_","-"),getattr(args,flag)])
                cmd.extend(["--concurrency",str(c),"--interactive-return","--policies","wave-prefix",
                            "--comparison-warmup","--prefix-trial","warm-on","--bucket-step","8",
                            "--group","4","--lanes","4","--out",str(folder)])
                subprocess.run(cmd,check=True)
            results[c].append(validate(json.loads(path.read_text()),c,rows))
    print("concurrency boundary aggregate_tok/s pooled_stream_decode_tok/s median_user_decode_tok/s median_user_e2e_tok/s p95_gap_ms p99_gap_ms")
    for c,runs in results.items():
        for i,side in enumerate(("client","worker")):
            print(c,side,*(round(statistics.median(col),3) for col in zip(*(r[i] for r in runs))))


if __name__ == "__main__":
    main()
