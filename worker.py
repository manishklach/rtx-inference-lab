"""Warm Runpod handler for the same seeded trace used by bench.py."""
import base64
import zlib

import runpod
import torch
from transformers import AutoModelForCausalLM

from bench import REVISION, generate

if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3090":
    raise RuntimeError("Benchmark requires an RTX 3090")
model = AutoModelForCausalLM.from_pretrained("distilgpt2", revision=REVISION)
model = model.eval().to(device="cuda", dtype=torch.float16)


@torch.inference_mode()
def handler(job):
    prompts = torch.tensor(job["input"]["prompts"], device="cuda", dtype=torch.long)
    if prompts.shape != (64, 32):
        raise ValueError("Expected 64 prompts of 32 tokens each")
    batch = job["input"]["batch"]
    if batch not in (1, 64):
        raise ValueError("Expected batch size 1 or 64")
    tokens = torch.cat([generate(model, chunk, 32, batch == 64)
                        for chunk in prompts.split(batch)])
    raw = tokens.cpu().numpy().astype("<u2").tobytes()
    return {"shape": list(tokens.shape), "tokens_u16le_zlib":
            base64.b64encode(zlib.compress(raw)).decode("ascii")}


runpod.serverless.start({"handler": handler})
