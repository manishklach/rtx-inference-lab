"""Run four counterbalanced vLLM upload/return trials and summarize both clocks."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/comparison"))
from compare import ORDERS, metrics
from rtx_benchmark import RequestRecord, shared_prefix_dataset, summarize

MODES = (("literal", "pipe"), ("prefix", "pipe"), ("literal", "pty"), ("prefix", "pty"))


def worker_metrics(trace, rows):
    records = [RequestRecord(r.req_id, len(r.prompt_ids), 0.0) for r in rows]
    for t, ids in trace["external"]["emission_frames"]:
        for req in ids:
            records[req].token_times.append(t)
    for r, ids in zip(records, trace["tokens"]):
        if len(r.token_times) != len(ids) or r.token_times != sorted(r.token_times):
            raise ValueError("Worker/client token count or order mismatch")
    end = max(r.token_times[-1] for r in records)
    s = summarize(records, end, [50, 99])
    return (s["output_throughput"], s["ttft_ms"]["p50"], s["ttft_ms"]["p99"], s["itl_ms"]["p99"])


def main():
    p = argparse.ArgumentParser()
    for flag in ("host","port","key","known-hosts"):
        p.add_argument("--"+flag)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--report",action="store_true")
    args = p.parse_args()
    rows = shared_prefix_dataset(100,384,128,128,.8,0)
    results = {m:[] for m in MODES}
    for block in range(args.blocks):
        for index in ORDERS[block % 4]:
            upload, channel = MODES[index]
            folder = args.out / f"block-{block+1:02}" / f"{upload}-{channel}"
            path = folder / "binary-burst-1.json"
            if not args.report and not path.exists():
                cmd = [sys.executable,str(ROOT/"experiments/v02/wire.py")]
                for name in ("host","port","key","known_hosts"):
                    cmd.extend(["--"+name.replace("_","-"),getattr(args,name)])
                cmd.extend(["--comparison-warmup","--prefix-trial","warm-on","--external-engine","vllm",
                            "--policies","wire","--lanes","4","--group","4","--bucket-step","8",
                            "--transport-profile",upload,"--out",str(folder)])
                if channel == "pty":
                    cmd.append("--interactive-return")
                subprocess.run(cmd,check=True)
            trace = json.loads(path.read_text())
            external, st = trace["external"], trace["cache_stats"]
            if (external["upload"] != upload or bool(trace.get("interactive_return")) != (channel=="pty")
                    or not external.get("hip") or not external["arch"].startswith("gfx942") or external["device_bytes"] < 190 * 2**30
                    or trace["prefix_trial"] != "warm-on" or st["requests"] != 100
                    or st["prompt_tokens"] != sum(len(r.prompt_ids) for r in rows)
                    or st["hit_requests"] != 100 or st["reused_tokens"] < 38400):
                raise ValueError(f"Invalid trial configuration or prefix reuse in {path}")
            client = metrics(trace, rows)
            results[upload,channel].append((*client[:4],*worker_metrics(trace,rows),client[-1]))
    print("upload return client(tok/s p50TTFT p99TTFT p99gap) worker(tok/s p50TTFT p99TTFT p99gap) generated")
    for mode, runs in results.items():
        print(*mode, *(round(statistics.median(col),2) for col in zip(*runs)))

if __name__ == "__main__":
    main()
