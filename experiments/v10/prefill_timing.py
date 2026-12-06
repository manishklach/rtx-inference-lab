"""Isolate cached prefill on the GPU using matched inputs and identical slots."""
import json
import time
from dataclasses import replace
import torch
from qwen_compact import CompactQwen
from prefix_cache import PrefixCache
from rtx_benchmark import shared_prefix_dataset

rows = shared_prefix_dataset(100, 384, 128, 128, .8, 0)
rows = [replace(r, max_tokens=1) for r in rows]
engine = CompactQwen(capacity=100, context=1280, prefill_budget=65536, fused=True, bucket_step=8)
engine.single_upload = engine.mixed = engine.tail_projection = True
engine.fast_store = engine.fuse_updates = True
engine.prefix_cache = PrefixCache()
engine.add_request(replace(rows[0], prompt_ids=rows[0].prompt_ids[:384]+[42,43]))
engine.step()

def first_wave(indexed):
    engine.indexed_prefill = indexed
    engine.free.sort(reverse=True)
    engine.prefix_cache.reset_counts()
    for r in rows:
        engine.add_request(r)
    torch.cuda.synchronize()
    start = time.perf_counter()
    events = engine.step()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter()-start)*1000
    assert len(events) == 100 and not engine.has_unfinished()
    assert engine.prefix_cache.reused == 38400
    return elapsed, [e.token_id for e in events]

_, reference = first_wave(False)
assert first_wave(True)[1] == reference
trials = []
for i in range(8):
    pair = {}
    for indexed in ((False, True) if i%2 == 0 else (True, False)):
        duration, ids = first_wave(indexed)
        assert ids == reference
        pair["indexed_ms" if indexed else "control_ms"] = duration
    trials.append(pair)
print(json.dumps(trials))
