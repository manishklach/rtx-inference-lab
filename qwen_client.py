"""Replay Huang's random dataset and time arrival-to-token receipt on the client."""
import argparse
import base64
import array
import json
import random
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from dataclasses import asdict

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "huang-reference"))
from bench.datasets import random_dataset
from bench.driver import arrival_times
from bench.metrics import summarize
from bench.types import RequestRecord


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["base", "final", "ours", "compact", "fused"])
    p.add_argument("mode", choices=["burst", "paced", "pipeline"])
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--known-hosts", required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT)
    p.add_argument("--capacity", type=int, default=64)
    p.add_argument("--prefill-budget", type=int, default=2048)
    args = p.parse_args()
    cwd = "/tmp/base" if args.engine == "base" else "/tmp/final"
    cmd = ["ssh", "-T", "-i", args.key, "-p", args.port, "-o", "BatchMode=yes",
           "-o", "UserKnownHostsFile=" + args.known_hosts, args.host,
           f"cd {cwd} && export PATH=/usr/local/cuda/bin:$PATH && "
           f"/tmp/final/.venv/bin/python -u /tmp/qwen_stream.py {args.engine} "
           f"{args.capacity} {args.prefill_budget}"]
    rows = random_dataset(100, 512, 128, 0.8, 0)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def receive():
        for line in proc.stdout:
            if line.startswith("EVENT "):
                return json.loads(line[6:])
        raise RuntimeError(f"Remote worker exited with {proc.wait()}")
    try:
        assert receive() == "ready"
        mode = args.mode
        rate = 1.8 if mode == 'paced' else float('inf')
        times = arrival_times(len(rows), rate, 1, random.Random(0))
        records = [RequestRecord(r.req_id, len(r.prompt_ids), t, []) for r,t in zip(rows,times)]
        tokens = [[] for _ in rows]
        def send(group):
            proc.stdin.write(json.dumps([asdict(r) for r in group]) + "\n")
            proc.stdin.flush()
        start = time.perf_counter()
        def arrivals():
            if mode == "pipeline":
                for i in range(0, len(rows), 8):
                    group = rows[i:i + 8]
                    packed = array.array("I", (v for r in group for v in r.prompt_ids))
                    if sys.byteorder != "little":
                        packed.byteswap()
                    payload = {
                        "rows": [(r.req_id, r.max_tokens, len(r.prompt_ids)) for r in group],
                        "packed": base64.b64encode(zlib.compress(packed.tobytes(), 1)).decode(),
                    }
                    proc.stdin.write(json.dumps(payload) + "\n")
                    proc.stdin.flush()
            elif mode == "burst":
                send(rows)
            else:
                for row, t in zip(rows, times):
                    time.sleep(max(0, start+t-time.perf_counter()))
                    send([row])
        sender = threading.Thread(target=arrivals)
        sender.start()
        completed = set()
        while len(completed) != len(rows):
            events = receive()
            elapsed = time.perf_counter() - start
            for i, token, done in events:
                tokens[i].append(token)
                records[i].token_times.append(elapsed)
                if done:
                    completed.add(i)
        sender.join()
        result = dict(engine=args.engine, mode=mode, summary=summarize(records,elapsed,[50,99]),
                      tokens=tokens, records=[asdict(r) for r in records])
        if args.engine in ("compact","fused"):
            result.update(capacity=args.capacity, prefill_budget=args.prefill_budget)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f"qwen-{args.engine}-{mode}.json").write_text(json.dumps(result))
        print(mode, result["summary"], flush=True)
    finally:
        proc.stdin.close()
        proc.wait()


if __name__ == "__main__":
    main()
