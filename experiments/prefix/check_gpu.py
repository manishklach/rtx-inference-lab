"""On-pod preflight: compare cold cache against full prefill at identical histories."""
import json
import sys
import torch

sys.path.insert(0, "/tmp/final")
from rtx_benchmark import shared_prefix_dataset
from rtx_benchmark import Request
from qwen_compact import CompactQwen
from prefix_cache import PrefixCache


@torch.inference_mode()
def main():
    engine = CompactQwen(capacity=100, context=1280, prefill_budget=65536, fused=True)
    engine.single_upload = engine.mixed = engine.tail_projection = True
    engine.fast_store = engine.fuse_updates = True
    rows = shared_prefix_dataset(100, 384, 128, 128, 0.8, 0)
    result = []
    scores = []
    hook = engine.head.register_forward_hook(lambda m, args, out: scores.append(out.cpu()))
    for enabled in (False, True):
        engine.free.sort(reverse=True)
        engine.prefix_cache = PrefixCache() if enabled else None
        for row in rows:
            engine.add_request(Request(row.req_id,row.prompt_ids,1))
        by_id = {}
        while engine.has_unfinished():
            events = engine.step()
            logits = scores.pop()
            for i,e in enumerate(events):
                by_id[e.req_id] = logits[i]
        result.append(torch.stack([by_id[r.req_id] for r in rows]).float())
    hook.remove()
    ref, actual = result
    picks = actual.argmax(-1)
    gaps = ref.amax(-1)-ref.gather(1,picks[:,None]).flatten()
    stats = engine.prefix_cache.stats()
    print(json.dumps(dict(cache=stats, matched=int((picks==ref.argmax(-1)).sum()),
                          max_reference_winner_gap=float(gaps.max()))))
    assert stats["reused_tokens"] == 38016
    assert torch.isfinite(actual).all() and gaps.max() < 0.5


if __name__ == "__main__":
    main()
