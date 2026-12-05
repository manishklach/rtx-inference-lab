"""In-process control using Huang's benchmark driver and the streaming client's trace."""
import json
import os
import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.getcwd())
from bench.datasets import random_dataset
from bench.driver import arrival_times, drive
from bench.metrics import summarize

engine_name, mode = sys.argv[1:]
if engine_name == "ours":
    from qwen_dense import DenseQwen
    engine = DenseQwen()
else:
    from bench.engine import make
    engine = make()
drive(engine, random_dataset(1, 512, 128, 0.8, 77))
requests = random_dataset(100, 512, 128, 0.8, 0)
rate = 1.8 if mode == "paced" else float("inf")
times = arrival_times(100, rate, 1, random.Random(0))
records, duration = drive(engine, [replace(r, arrival_time=t) for r,t in zip(requests,times)])
Path(f"/tmp/qwen-{engine_name}-worker-{mode}.json").write_text(
    json.dumps(summarize(records, duration, [50, 99]), indent=2))
