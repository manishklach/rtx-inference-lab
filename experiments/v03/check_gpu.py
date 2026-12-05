"""Compare a mixed step to separate prefill and cached decode on identical prefixes."""
import json
import sys
from itertools import accumulate
from pathlib import Path

import torch

sys.path.insert(0, "/tmp/final")
from rtx_benchmark import Request
from qwen_compact import CompactQwen


@torch.inference_mode()
def main():
    torch.manual_seed(26)
    engine = CompactQwen(capacity=4,context=64,prefill_budget=16,fused=True)
    def gpu(vals):
        return torch.tensor(vals,device="cuda",dtype=torch.int32)
    def prompt_batch(slots,lengths):
        ids=torch.randint(151643,(sum(lengths),),device="cuda",dtype=torch.int32)
        return [ids,gpu([s for s,n in zip(slots,lengths) for _ in range(n)]),
                gpu([j for n in lengths for j in range(n)]),gpu([0,*accumulate(lengths)]),max(lengths)]
    prior=prompt_batch([2,0],[15,6])
    sampled=engine._forward(*prior).int()
    decode=[sampled,gpu([2,0]),gpu([15,6])]
    new=prompt_batch([1,3],[11,4])
    scores=[]
    def capture(module,inputs,out):
        scores.append(out.clone().float())
    hook=engine.head.register_forward_hook(capture)
    engine._forward(*new)
    engine._forward(*decode)
    engine._forward(*[torch.cat([a,b]) for a,b in zip(new[:3],decode)],
                    *new[3:],decode_count=2)
    hook.remove()
    independent=torch.cat(scores[:2])
    mixed=scores[-1]
    picks=mixed.argmax(-1)
    gaps=(independent.amax(-1)-independent.gather(1,picks[:,None]).flatten()).tolist()
    assert max(gaps)<0.5, gaps
    assert torch.isfinite(mixed).all()
    # Force mixed steps, slot reuse, and different completion limits.
    engine.mixed=True
    requests=[Request(i,torch.randint(151643,(n,)).tolist(),limit)
              for i,(n,limit) in enumerate([(7,4),(12,2),(8,4),(13,1),(6,3)])]
    for req in requests:
        engine.add_request(req)
    outputs=[[] for _ in requests]
    mixed_steps=0
    finished=set()
    while engine.has_unfinished():
        mixed_steps+=bool(engine.waiting and engine.free and engine.live)
        for e in engine.step():
            assert e.req_id not in finished
            outputs[e.req_id].append(e.token_id)
            if e.finished:
                finished.add(e.req_id)
    assert mixed_steps and sorted(engine.free)==list(range(4)) and len(finished)==5
    for req,ids in zip(requests,outputs):
        assert len(ids)==req.max_tokens or ids[-1] in engine.eos
    Path("/tmp/v03-gpu.json").write_text(json.dumps(dict(
        sampled_rows=4,agreement=int((picks==independent.argmax(-1)).sum()),
        worst_winner_gap=max(gaps),max_absolute_logit_delta=(mixed-independent).abs().max().item(),
        mixed_steps=mixed_steps,completed=len(finished)),indent=2))


if __name__=="__main__":
    main()
