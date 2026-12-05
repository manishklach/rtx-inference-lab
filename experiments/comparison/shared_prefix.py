"""Replay and report the shared-prefix workload across four engines."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

from compare import ENGINES, ORDERS, ROOT, metrics
from rtx_benchmark import shared_prefix_dataset

MODES = ("cold-off", "cold-on", "warm-off", "warm-on")


def main():
    p = argparse.ArgumentParser()
    for field in ("host", "port", "key", "known-hosts"):
        p.add_argument("--" + field)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    rows = shared_prefix_dataset(100, 384, 128, 128, 0.8, 0)
    total = sum(len(r.prompt_ids) for r in rows)
    values = {}
    for block in range(args.blocks):
        for mode_index in ORDERS[block % 4]:
            mode = MODES[mode_index]
            for index in ORDERS[(block + mode_index) % 4]:
                engine = ENGINES[index]
                external = engine in ("vllm", "sglang")
                folder = args.out / f"block-{block+1:02}" / mode / engine
                path = folder / "binary-burst-1.json"
                if not path.exists() and not args.report:
                    cmd = [sys.executable, str(ROOT/"experiments/v02/wire.py")]
                    for field in ("host", "port", "key", "known_hosts"):
                        cmd.extend(["--"+field.replace("_","-"), getattr(args,field)])
                    cmd.extend(["--lanes","4","--group","4","--bucket-step","8",
                                "--comparison-warmup","--prefix-trial",mode,"--out",str(folder),
                                "--policies","wire" if external else engine])
                    if external:
                        cmd.extend(["--external-engine",engine])
                    subprocess.run(cmd, check=True)
                trace = json.loads(path.read_text())
                if trace["prefix_trial"] != mode or trace.get("external",{}).get("engine",trace.get("policy")) != engine:
                    raise ValueError(f"Configuration mismatch in {path}")
                speed, ttft, tail, gap, _ = metrics(trace, rows)
                st = trace["cache_stats"]
                hits, reused = st.get("hit_requests",0), st.get("reused_tokens",0)
                if mode.endswith("on") or external:
                    if st["requests"] != 100 or st["prompt_tokens"] != total:
                        raise ValueError(f"Incomplete cache counters in {path}")
                if not (0 <= hits <= 100 and hits <= reused <= total and st["peak_device_bytes"] > 0):
                    raise ValueError(f"Invalid measurements in {path}")
                if mode.endswith("off") and (hits or reused):
                    raise ValueError(f"Unexpected cache reuse in {path}")
                values.setdefault((engine,mode),[]).append(
                    (hits,100*reused/total,speed,ttft,tail,gap,st["peak_device_bytes"]/2**20))
    print("engine mode hit_pct reused_pct tok_s median_ttft_ms p99_ttft_ms p99_gap_ms peak_device_MiB")
    for engine in ENGINES:
        for mode in MODES:
            print(engine, mode, *(round(statistics.median(col),2)
                                  for col in zip(*values[engine,mode])))


if __name__ == "__main__":
    main()
