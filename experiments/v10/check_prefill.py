"""Compare stock and indexed prefill in identical slots, including greedy EOS."""
import json
from dataclasses import replace
from prefix_cache import PrefixCache
from qwen_compact import CompactQwen
from rtx_benchmark import shared_prefix_dataset

rows = shared_prefix_dataset(100,384,128,128,.8,0)
engine = CompactQwen(capacity=100, context=1280, prefill_budget=65536, fused=True, bucket_step=8)
engine.single_upload = engine.mixed = engine.tail_projection = True
engine.fast_store = engine.fuse_updates = True
results = []
for enabled in (False, True):
    engine.indexed_prefill = enabled
    engine.free.sort(reverse=True)
    engine.prefix_cache = PrefixCache()
    engine.add_request(replace(rows[0], prompt_ids=rows[0].prompt_ids[:384]+[42,43], max_tokens=1))
    while engine.has_unfinished():
        engine.step()
    for req in rows:
        engine.add_request(req)
    tokens = [[] for _ in rows]
    while engine.has_unfinished():
        for event in engine.step():
            tokens[event.req_id].append(event.token_id)
    results.append(tokens)
matched = sum(a == b for a,b in zip(*results))
print(json.dumps(dict(matching_sequences=matched, total_sequences=len(rows),
                      output_tokens=[sum(map(len, r)) for r in results])))
assert matched == len(rows)
