"""Compare the optimized and original decoder on the same 100 prompt histories."""
import json
import sys
from itertools import accumulate

import torch

sys.path.insert(0, "/tmp/final")
from bench.datasets import random_dataset
from qwen_compact import CompactQwen


@torch.inference_mode()
def main():
    rows = random_dataset(100, 512, 128, 0.8, 0)
    model = CompactQwen(capacity=100, fused=True)
    def ints(x):
        return torch.tensor(x, device="cuda", dtype=torch.int32)
    lengths = [len(r.prompt_ids) for r in rows]
    args = (ints([t for r in rows for t in r.prompt_ids]),
            ints([i for i,n in enumerate(lengths) for _ in range(n)]),
            ints([j for n in lengths for j in range(n)]),
            ints([0, *accumulate(lengths)]), max(lengths))
    scores = []
    hook = model.head.register_forward_hook(lambda m, a, out: scores.append(out.detach().float()))
    references = []
    for optimized in (False, True):
        model.fuse_updates = model.tail_projection = model.fast_store = optimized
        model._forward(*args)
        # Replay the reference token at every decode step for identical histories.
        model.fuse_updates = False
        for step in range(2):
            ids = references[step].argmax(-1) if optimized else scores[-1].argmax(-1)
            model._forward(ids.int(), ints(list(range(100))), ints([n+step for n in lengths]))
        if not optimized:
            references = scores[:]
            scores.clear()
    hook.remove()
    result = []
    for ref, candidate in zip(references, scores, strict=True):
        ids = candidate.argmax(-1)
        gap = (ref.amax(-1) - ref.gather(-1, ids[:,None]).flatten()).max().item()
        assert torch.isfinite(candidate).all() and gap < 0.5
        result.append(dict(rows=100, equal=int((ids == ref.argmax(-1)).sum()),
                           max_reference_winner_gap=gap))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
