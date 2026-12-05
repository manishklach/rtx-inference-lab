"""Synchronized wall time per step; attribute phase and wasted dense row slots."""

import json
import os
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, os.getcwd())
from bench.datasets import random_dataset
from qwen_dense import DenseQwen

engine = DenseQwen()
for req in random_dataset(1, 512, 128, 0.8, 77):
    engine.add_request(req)
while engine.has_unfinished():
    engine.step()
for req in random_dataset(100, 512, 128, 0.8, 0):
    engine.add_request(req)
rows = []
while engine.has_unfinished():
    prefill = not engine.rows
    width = min(engine.batch, len(engine.queue)) if prefill else len(engine.rows)
    torch.cuda.synchronize()
    start = time.perf_counter()
    events = engine.step()
    torch.cuda.synchronize()
    rows.append(
        dict(
            phase="prefill" if prefill else "decode",
            slots=width,
            emitted=len(events),
            elapsed_ms=1000 * (time.perf_counter() - start),
        )
    )
Path("/tmp/dense-profile.json").write_text(json.dumps(rows))
