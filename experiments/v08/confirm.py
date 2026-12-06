"""Validate every burst and count joint SLA passes before aggregating trials."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"experiments/comparison"),str(ROOT/"experiments/v07")]
from compare import metrics
from profile_gaps import gap_stats
from rtx_benchmark import shared_prefix_dataset

ROWS = shared_prefix_dataset(100,384,128,128,.8,0)


def summary(path):
    d = json.loads(path.read_text())
    c = d["cache_stats"]
    if (d["policy"] != "wave-prefix" or d["prefix_trial"] != "warm-on" or d["concurrency"] != 100
            or c["hit_requests"] != 100 or c["reused_tokens"] != 38400 or c["prompt_tokens"] != 51443):
        raise ValueError(f"Wrong workload in {path}")
    speed, ttft, tail, gap, _ = metrics(d, ROWS)
    _, worker_gap, matched, _ = gap_stats(d)
    return speed, ttft, tail, gap, worker_gap, matched


def args_for(mode, port):
    if mode == "control":
        return ["--interactive-return"]
    if mode == "window":
        return ["--window-return","--tls-port",str(port)]
    if mode == "sharded-pty":
        return ["--interactive-return","--sharded-upload"]
    args = ["--tls-port",str(port),"--return-copies",mode.split("-")[0].removeprefix("stripe"),"--striped","--sharded-upload"]
    if mode.endswith("-mirror"):
        args.append("--mirror")
    return args


def main():
    p = argparse.ArgumentParser()
    for flag in ("host","port","key","known-hosts","tls-port"):
        p.add_argument("--"+flag)
    p.add_argument("--candidate", choices=["stripe4","stripe8","stripe12","stripe12-mirror","window","sharded-pty"], required=True)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    modes = ["control",args.candidate]
    values = {m:[] for m in modes}
    for block in range(args.blocks):
        for mode in (modes if block%2==0 else modes[::-1]):
            folder = args.out/f"block-{block+1:02}"/mode
            trace = folder/"binary-burst-1.json"
            if not trace.exists() and not args.report:
                cmd = [sys.executable, str(ROOT/"experiments/v02/wire.py")]
                for flag in ("host","port","key","known_hosts"):
                    cmd.extend(["--"+flag.replace("_","-"), getattr(args,flag)])
                cmd += ["--concurrency","100","--prefix-trial","warm-on","--comparison-warmup",
                        "--lanes","4","--group","4","--bucket-step","8","--policies","wave-prefix",
                        "--out",str(folder),*args_for(mode,args.tls_port)]
                subprocess.run(cmd, check=True)
            d=json.loads(trace.read_text())
            if mode.startswith("stripe"):
                if not d.get("striped") or not d.get("sharded_upload") or d["return_copies"] != int(mode.split("-")[0][6:]) or bool(d.get("mirror")) != mode.endswith("-mirror"):
                    raise ValueError("Unexpected candidate")
            elif mode == "window" and not d.get("window_return"):
                raise ValueError("Unexpected return channel")
            elif mode in ("control","sharded-pty") and (not d.get("interactive_return")
                    or bool(d.get("sharded_upload")) != (mode=="sharded-pty")):
                raise ValueError("Unexpected PTY configuration")
            values[mode].append(summary(trace))
    print("mode tok/s p50TTFT p99TTFT client_gap worker_gap worker_gap_at_client_tail")
    for mode,runs in values.items():
        print(mode,*(round(median(c),2) for c in zip(*runs)))
        print("gap <54, throughput >=3500, joint, joint plus both TTFT <=635:",
              sum(r[3]<54 for r in runs),sum(r[0]>=3500 for r in runs),
              sum(r[3]<54 and r[0]>=3500 for r in runs),
              sum(r[3]<54 and r[0]>=3500 and max(r[1:3])<=635 for r in runs),"of",len(runs))


if __name__ == "__main__":
    main()
