"""Replay the archived first disagreement for every mismatched burst request."""

import json
import os
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.getcwd())
from bench.datasets import random_dataset
from qwen_dense import DenseQwen


def describe(scores, a, b):
    scores = scores.flatten().float()
    top = scores.topk(2)
    return dict(
        winner=scores.argmax().item(),
        margin=(top.values[0] - top.values[1]).item(),
        ours_minus_final=(scores[a] - scores[b]).item(),
        ranks=[int((scores > scores[t]).sum()) + 1 for t in (a, b)],
        maxima=int((scores == scores.max()).sum()),
    )


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    requests = random_dataset(100, 512, 128, 0.8, 0)
    ours, final = [
        json.loads(Path(f"/tmp/qwen-{n}-burst.json").read_text())["tokens"]
        for n in ("ours", "final")
    ]
    cases = {}
    for i, (a, b) in enumerate(zip(ours, final, strict=True)):
        if a != b:
            j = next(k for k, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
            cases[i] = dict(request=i, step=j, ours=a[j], final=b[j])
    engine = DenseQwen()
    model = engine.lm
    head = model.lm_head

    def capture(module, args, output):
        for row, req in enumerate(engine.rows):
            c = cases.get(req.req_id)
            if c and c["step"] == engine.step_count:
                a, b = c["ours"], c["final"]
                c["batch_cached"] = describe(output[row], a, b)
                c["fp32_head"] = describe(
                    args[0][row].float() @ head.weight.float().T, a, b
                )

    hook = head.register_forward_hook(capture)
    forward = engine.forward

    def teacher_forced(*args):
        tokens = forward(*args)
        for row, req in enumerate(engine.rows):
            if engine.step_count < len(ours[req.req_id]):
                tokens[row] = ours[req.req_id][engine.step_count]
        return tokens

    engine.forward = teacher_forced
    for req in requests:
        engine.add_request(req)
    while engine.has_unfinished():
        engine.step()
    hook.remove()
    for dtype, label in [
        (torch.bfloat16, "single_bf16"),
        (torch.float32, "single_fp32"),
    ]:
        if dtype == torch.float32:
            model = (
                AutoModelForCausalLM.from_pretrained(
                    "Qwen/Qwen3-0.6B",
                    revision="c1899de289a04d12100db370d81485cdf75e47ca",
                    dtype=dtype,
                )
                .eval()
                .cuda()
            )
        for i, c in cases.items():
            prompt = requests[i].prompt_ids
            prefix = ours[i][: c["step"]]
            ids = torch.tensor([prompt + prefix], device="cuda")
            out = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            c[label] = describe(out, c["ours"], c["final"])
            if dtype == torch.bfloat16:
                # Same HF model, same tokens; change only incremental vs full forward.
                output = model(ids[:, : len(prompt)], use_cache=True, logits_to_keep=1)
                for pos in range(len(prompt), ids.size(1)):
                    output = model(
                        ids[:, pos : pos + 1],
                        past_key_values=output.past_key_values,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                c["single_cached_bf16"] = describe(
                    output.logits[0, -1], c["ours"], c["final"]
                )
            else:
                c["rounded_fp32_logits"] = describe(
                    out.bfloat16(), c["ours"], c["final"]
                )
    Path("/tmp/divergences.json").write_text(json.dumps(list(cases.values()), indent=2))


if __name__ == "__main__":
    main()
