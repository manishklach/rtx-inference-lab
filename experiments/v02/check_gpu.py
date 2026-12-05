"""GPU regression for the fused pointwise kernels and decode after KV-slot reuse."""

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.getcwd())
from rtx_benchmark import Request
import qwen_kernels
from qwen_compact import CompactQwen


@torch.inference_mode()
def main():
    torch.manual_seed(11)
    engine = CompactQwen(capacity=2, context=64, prefill_budget=16, fused=True)
    block = engine.core.layers[0]
    errors = {}

    def compare(name, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.02)
        errors[name] = (actual.float() - expected.float()).abs().max().item()

    for n in (1, 7, 33):
        x = engine.head.weight.new_empty((n, engine.core.config.hidden_size)).normal_()
        compare(
            f"rms_{n}",
            qwen_kernels.rms(x, block.input_layernorm),
            block.input_layernorm(x),
        )
        proj = F.linear(x, engine.qkv[0])
        pos = torch.arange(n, device=x.device)[None]
        c, s = engine.core.rotary_emb(x, pos)
        c, s = c[0, :, None], s[0, :, None]
        q, k, v = qwen_kernels.qkv_rope(
            proj, block.self_attn, c, s, engine.widths, engine.d
        )
        for actual, part, norm, name in zip(
            (q, k),
            proj.split(engine.widths, -1)[:2],
            (block.self_attn.q_norm, block.self_attn.k_norm),
            ("q", "k"),
        ):
            z = norm(part.reshape(n, -1, engine.d))
            left, right = z.chunk(2, -1)
            compare(f"{name}_{n}", actual, z * c + torch.cat((-right, left), -1) * s)
        gate_up = F.linear(x, engine.gate_up[0])
        gate, up = gate_up.chunk(2, -1)
        compare(f"swiglu_{n}", qwen_kernels.swiglu(gate_up), F.silu(gate) * up)
    requests = [
        Request(i, torch.randint(151643, (length,)).tolist(), limit)
        for i, (length, limit) in enumerate([(4, 2), (7, 5), (13, 1), (3, 6), (8, 3)])
    ]
    reference = (
        AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B",
            revision="c1899de289a04d12100db370d81485cdf75e47ca",
            dtype=torch.float32,
        )
        .cuda()
        .eval()
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    outputs = [[] for _ in requests]
    done = set()
    for r in requests:
        engine.add_request(r)
    while engine.has_unfinished():
        for event in engine.step():
            i = event.req_id
            assert i not in done
            outputs[i].append(event.token_id)
            if event.finished:
                done.add(i)
    assert len(done) == len(requests) and sorted(engine.free) == [0, 1]
    gaps = []
    for r, seq in zip(requests, outputs, strict=True):
        assert len(seq) == r.max_tokens or seq[-1] in engine.eos
        ids = torch.tensor([r.prompt_ids + seq[:-1]], device="cuda")
        scores = reference(ids, use_cache=False, logits_to_keep=len(seq)).logits[0]
        gaps.extend(
            (scores.max(1).values - scores[torch.arange(len(seq)), seq]).tolist()
        )
    assert max(gaps) < 0.5, gaps
    Path("/tmp/gpu-check.json").write_text(
        json.dumps(
            dict(
                kernel_max_abs=errors,
                tested_tokens=len(gaps),
                fp32_matches=gaps.count(0.0),
                worst_fp32_logit_gap=max(gaps),
                requests=len(requests),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
