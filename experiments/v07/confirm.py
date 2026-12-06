"""Rotate matched primed controls and one candidate on a single RTX worker."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"experiments/comparison"))
from compare import metrics
from rtx_benchmark import shared_prefix_dataset


def main():
    p = argparse.ArgumentParser()
    for flag in ("host","port","key","known-hosts"):
        p.add_argument("--"+flag)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--candidate",required=True)
    p.add_argument("--interactive-return", action="store_true", help="Use raw PTY return for the candidate only")
    p.add_argument("--blocks",type=int,default=6)
    p.add_argument("--report",action="store_true")
    args = p.parse_args()
    from itertools import permutations
    trials = [("wave-fifo","warm-on"),(args.candidate,"warm-on"),("wave-fifo","warm-off")]
    orders = list(permutations(trials))
    rows = shared_prefix_dataset(100,384,128,128,0.8,0)
    values = {t:[] for t in trials}
    for block in range(args.blocks):
        for policy,mode in orders[block%len(orders)]:
            folder = args.out / f"block-{block+1:02}" / (policy+"-"+mode)
            path = folder / "binary-burst-1.json"
            if not args.report and not path.exists():
                cmd = [sys.executable,str(ROOT/"experiments/v02/wire.py")]
                for flag in ("host","port","key","known_hosts"):
                    cmd.extend(["--"+flag.replace("_","-"),getattr(args,flag)])
                cmd.extend(["--lanes","4","--group","4","--bucket-step","8","--comparison-warmup",
                            "--prefix-trial",mode,"--policies",policy,"--out",str(folder)])
                if policy == args.candidate and args.interactive_return:
                    cmd.append("--interactive-return")
                subprocess.run(cmd,check=True)
            d=json.loads(path.read_text())
            if d["policy"] != policy or d["prefix_trial"] != mode or bool(d.get("interactive_return")) != (policy == args.candidate and args.interactive_return):
                raise ValueError(f"Unexpected configuration in {path}")
            expected = 38400 if mode.endswith("-on") else 0
            if d["cache_stats"].get("reused_tokens",0) != expected:
                raise ValueError(f"Unexpected prefix reuse in {path}")
            values[policy,mode].append(metrics(d,rows))
    print("policy cache output_tok/s TTFT_p50_ms TTFT_p99_ms gap_p99_ms output_IDs")
    for trial, runs in values.items():
        print(*trial, *(round(statistics.median(c),2) for c in zip(*runs)))


if __name__ == "__main__":
    main()
