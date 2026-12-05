"""Measure compact scheduler configurations independently of network timing."""

import gc
import json
import os
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, os.getcwd())
from bench.datasets import random_dataset
from qwen_compact import CompactQwen


def run(capacity, budget):
    engine = CompactQwen(capacity=capacity, prefill_budget=budget)
    for req in random_dataset(1, 512, 128, 0.8, 77):
        engine.add_request(req)
    while engine.has_unfinished():
        engine.step()
    total = 0
    phases = dict(prefill=0.0, decode=0.0)
    for req in random_dataset(100, 512, 128, 0.8, 0):
        engine.add_request(req)
    start = time.perf_counter()
    while engine.has_unfinished():
        before = time.perf_counter()
        total += len(engine.step())
        phases["prefill" if engine.just_prefilled else "decode"] += (
            time.perf_counter() - before
        )
    duration = time.perf_counter() - start
    return dict(
        capacity=capacity,
        budget=budget,
        output_tokens=total,
        seconds=duration,
        output_tok_s=total / duration,
        phase_seconds=phases,
    )


results = []
for capacity, budget in [(64, 2048), (64, 8192), (100, 8192), (100, 4096)]:
    results.append(run(capacity, budget))
    Path("/tmp/sweep.json").write_text(json.dumps(results, indent=2))
    gc.collect()
    torch.cuda.empty_cache()
