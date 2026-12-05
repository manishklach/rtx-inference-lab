"""Run one engine per warm burst and report medians from validated client traces."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "huang-reference"))
from bench.datasets import random_dataset
from bench.metrics import summarize
from bench.types import RequestRecord

ENGINES = ("mix4096-upload", "wave-fifo", "vllm", "sglang")
ORDERS = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))


def metrics(trace, rows):
    tokens = trace["tokens"]
    records = [RequestRecord(**r) for r in trace["records"]]
    if len(tokens) != 100 or sorted(r.req_id for r in records) != list(range(100)):
        raise ValueError("Incomplete burst")
    for r in records:
        ids, times, req = tokens[r.req_id], r.token_times, rows[r.req_id]
        if (r.arrival_time != 0 or r.prompt_len != len(req.prompt_ids) or
                not 0 < len(ids) == len(times) <= req.max_tokens or times != sorted(times)
                or (len(ids) < req.max_tokens and ids[-1] not in (151643,151645))
                or any(t in (151643,151645) for t in ids[:-1])):
            raise ValueError(f"Invalid result for request {r.req_id}")
    s = summarize(records, max(r.token_times[-1] for r in records), [50,99])
    return (s["output_throughput"], s["ttft_ms"]["p50"], s["ttft_ms"]["p99"],
            s["itl_ms"]["p99"], s["output_tokens"])


def main():
    p = argparse.ArgumentParser()
    for field in ("host","port","key","known-hosts"):
        p.add_argument("--"+field)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.blocks < 1:
        p.error("--blocks must be positive")
    rows = random_dataset(100,512,128,0.8,0)
    print(f"{len(rows)} requests, {sum(len(r.prompt_ids) for r in rows)} input tokens")
    if not args.report and not args.dry_run and not all((args.host,args.port,args.key,args.known_hosts)):
        p.error("SSH host, port, key and known-hosts are required")
    values = {name: [] for name in ENGINES}
    for block in range(args.blocks):
        for index in ORDERS[block % 4]:
            name = ENGINES[index]
            folder = args.out / f"block-{block+1:02}" / name
            trace = folder / "binary-burst-1.json"
            if args.dry_run:
                print(folder)
                continue
            if not args.report:
                if trace.exists():
                    raise FileExistsError(f"Choose a fresh output directory: {trace}")
                external = name in ("vllm","sglang")
                cmd = [sys.executable, str(ROOT/"experiments/v02/wire.py"), "--host", args.host,
                       "--port",args.port,"--key",args.key,"--known-hosts",args.known_hosts,
                       "--comparison-warmup","--lanes","4","--group","4","--bucket-step","8","--out",str(folder),
                       "--policies","wire" if external else name]
                if external:
                    cmd.extend(["--external-engine",name])
                subprocess.run(cmd, check=True)
            result = json.loads(trace.read_text())
            if result.get("external", {}).get("engine", result.get("policy")) != name:
                raise ValueError(f"Wrong engine in {trace}")
            values[name].append(metrics(result, rows))
    if not args.dry_run:
        print("engine bursts output_tok/s p50_TTFT_ms p99_TTFT_ms p99_gap_ms generated_tokens")
        for engine, runs in values.items():
            print(engine, len(runs), *(round(statistics.median(v),2) for v in zip(*runs)))


if __name__ == "__main__":
    main()
