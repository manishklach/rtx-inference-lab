"""Run a balanced cold/primed, off/on comparison with one fresh worker per burst."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"experiments/comparison"))
from compare import ORDERS, metrics
from bench.datasets import shared_prefix_dataset


def main():
    p = argparse.ArgumentParser()
    for field in ("host", "port", "key", "known-hosts"):
        p.add_argument("--" + field)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--policy", choices=["wave-fifo","mix4096-upload"], default="wave-fifo")
    p.add_argument("--report", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.blocks < 1:
        p.error("Positive block count required")
    rows = shared_prefix_dataset(100,384,128,128,0.8,0)
    total = sum(len(r.prompt_ids) for r in rows)
    modes = ("cold-off","cold-on","warm-off","warm-on")
    values = {mode: [] for mode in modes}
    print(f"100 simultaneous requests, {total} input IDs, policy {args.policy}")
    for block in range(args.blocks):
        for index in ORDERS[block % len(ORDERS)]:
            mode = modes[index]
            folder = args.out / args.policy / f"block-{block+1:02}" / mode
            path = folder / "binary-burst-1.json"
            if args.dry_run:
                print(folder)
                continue
            if not args.report:
                if path.exists():
                    raise FileExistsError(path)
                if not all((args.host,args.port,args.key,args.known_hosts)):
                    p.error("Supply SSH connection arguments")
                subprocess.run([sys.executable,str(ROOT/"experiments/v02/wire.py"),
                    "--host",args.host,"--port",args.port,"--key",args.key,"--known-hosts",args.known_hosts,
                    "--lanes","4","--group","4","--bucket-step","8","--comparison-warmup",
                    "--policies",args.policy,"--prefix-trial",mode,"--out",str(folder)],check=True)
            d = json.loads(path.read_text())
            if d["prefix_trial"] != mode or d["policy"] != args.policy:
                raise ValueError(f"Unexpected configuration in {path}")
            throughput, median_ttft, tail_ttft, gap, generated = metrics(d, rows)
            st = d["cache_stats"]
            hits = reused = 0
            if mode.endswith("-on"):
                hits, reused = st["hit_requests"], st["reused_tokens"]
                if st["requests"] != len(rows) or st["prompt_tokens"] != total or reused != hits*384:
                    raise ValueError(f"Inconsistent cache accounting in {path}")
            values[mode].append((hits/len(rows)*100,reused/total*100,throughput,median_ttft,
                tail_ttft,gap,st["peak_allocated_bytes"]/2**20,st["peak_reserved_bytes"]/2**20,generated))
    if not args.dry_run:
        print("mode hit_requests_% reused_input_% output_tok/s TTFT_p50_ms TTFT_p99_ms "
              "gap_p99_ms peak_allocated_MiB peak_reserved_MiB generated_IDs")
        for mode, runs in values.items():
            print(mode, *(round(statistics.median(v),2) for v in zip(*runs)))


if __name__ == "__main__":
    main()
