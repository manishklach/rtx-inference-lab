"""Fixed-work DistilGPT2 serving benchmark. Run with Python and PyTorch."""
import argparse
import json
import statistics
import time

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM


REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"


def forward(model, ids, offset, cache):
    """Process a prompt or a single decode token at the indicated position."""
    batch, length = ids.shape
    end = offset + length
    pos = torch.arange(offset, end, device=ids.device)
    core = model.transformer
    hidden = core.wte(ids) + core.wpe(pos)
    for index, layer in enumerate(core.h):
        projected = layer.attn.c_attn(layer.ln_1(hidden))
        heads = model.config.n_head
        q, k, v = projected.view(batch, length, 3, heads, -1).permute(2, 0, 3, 1, 4)
        if cache is not None:
            keys, values = cache[index]
            keys[:, :, offset:end].copy_(k)
            values[:, :, offset:end].copy_(v)
            k, v = keys[:, :, :end], values[:, :, :end]
        attended = scaled_dot_product_attention(q, k, v, is_causal=length > 1)
        hidden = hidden + layer.attn.c_proj(attended.transpose(1, 2).reshape(batch, length, -1))
        hidden = hidden + layer.mlp(layer.ln_2(hidden))
    return model.lm_head(core.ln_f(hidden[:, -1:]))


def generate(model, prompt, steps, cached):
    batch, length = prompt.shape
    config = model.config
    cache = None
    if cached:
        shape = (config.n_layer, 2, batch, config.n_head, length + steps, config.n_embd // config.n_head)
        cache = model.transformer.wte.weight.new_empty(shape)
    current = prompt
    offset = 0
    generated = []
    for _ in range(steps):
        token = forward(model, current, offset, cache).argmax(-1)
        generated.append(token)
        if cached:
            offset += current.shape[1]
            current = token
        else:
            current = torch.cat((current, token), dim=1)
    return torch.cat(generated, dim=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.requests, args.steps, args.repeats, *args.batches) < 1 or max(args.batches) > args.requests:
        parser.error("Use positive counts and batch sizes within the request count")
    device = args.device
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained("distilgpt2", revision=REVISION).eval()
    model.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    prompts = torch.randint(0, model.config.vocab_size, (args.requests, 32),
                            generator=torch.Generator().manual_seed(42)).to(device)
    if prompts.shape[1] + args.steps > model.config.n_positions:
        parser.error("Requested generation exceeds model context")
    sample = prompts[:2]
    reference = sample
    for _ in range(4):
        logits = model(reference, use_cache=False).logits[:, -1:]
        reference = torch.cat((reference, logits.argmax(-1)), dim=1)
    for cached in (False, True):
        torch.testing.assert_close(generate(model, sample, 4, cached), reference[:, -4:])
    print(json.dumps(dict(device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                          model="distilgpt2", revision=REVISION, dtype=str(model.dtype),
                          torch=torch.__version__, prompt_tokens=32, settings=vars(args))), flush=True)
    for cached, batch in [(False, 1)] + [(True, b) for b in args.batches]:
        generate(model, prompts[:batch], args.steps, cached)
        times = []
        for _ in range(args.repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for chunk in prompts.split(batch):
                generate(model, chunk, args.steps, cached)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        print(json.dumps(dict(kv_cache=cached, batch=batch, seconds=times,
                              output_tok_s=args.requests * args.steps / statistics.median(times))), flush=True)


if __name__ == "__main__":
    main()
