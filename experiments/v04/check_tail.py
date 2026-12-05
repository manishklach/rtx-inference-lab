"""Compare full and selected final-layer projections on identical device inputs."""
import json
import sys

import torch

sys.path.insert(0, "/tmp/final")
from qwen_compact import CompactQwen


@torch.inference_mode()
def main():
    torch.manual_seed(29)
    model = CompactQwen(capacity=8, context=64, prefill_budget=64, fused=True, capture_fused_decode=True)
    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)
    def prompts(slots, lengths):
        from itertools import accumulate
        return (
            torch.randint(151643, (sum(lengths),), device="cuda", dtype=torch.int32),
            ints([s for s, n in zip(slots, lengths) for _ in range(n)]),
            ints([i for n in lengths for i in range(n)]),
            ints([0, *accumulate(lengths)]), max(lengths))
    prior = prompts([5, 1], [10, 12])
    old = model._forward(*prior).int()
    fresh = prompts([2, 0, 4], [9, 13, 5])
    mixed = tuple(torch.cat((a, b)) for a, b in zip(fresh[:3], (old, ints([5, 1]), ints([10, 12]))))
    scores = []
    hook = model.head.register_forward_hook(lambda m, args, out: scores.append(out.float().clone()))
    results = []
    for args in (fresh, (*mixed, *fresh[3:], 2)):
        scores.clear()
        for mode in (False, True):
            model.tail_projection = mode
            model.fast_store = mode
            model.fuse_updates = mode
            model._forward(*args)
        ref, opt = scores
        ids = opt.argmax(-1, keepdim=True)
        margin = (ref.amax(-1) - ref.gather(-1, ids).flatten()).max().item()
        assert torch.isfinite(opt).all() and margin < 0.5
        results.append(dict(rows=len(ref), equal=int((ref.argmax(-1) == ids.flatten()).sum()),
                            worst_winner_gap=margin, max_logit_delta=(ref-opt).abs().max().item()))
    hook.remove()
    graph_outputs = []
    for graphs in (model.graphs, model.fused_graphs):
        graph, inputs, output = graphs[2]
        inputs.copy_(torch.stack((old, ints([5, 1]), ints([10, 12]))))
        graph.replay()
        graph_outputs.append(output.clone())
    assert torch.equal(*graph_outputs)
    print(json.dumps(dict(logits=results, matched_decode_rows=2)))


if __name__ == "__main__":
    main()
