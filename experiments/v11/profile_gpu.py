"""On-pod CUDA timings. Fixed KV contents remove sampling and network variability."""
import argparse
import json
from statistics import median

import torch
from flash_attn import flash_attn_with_kvcache
from qwen_compact import CompactQwen


def measure(action, iterations):
    for _ in range(5):
        action()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iterations):
        action()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=32)
    args = parser.parse_args()
    engine = CompactQwen(capacity=1, context=10240, fused=True, capture_fused_decode=True)
    for cache in engine.cache:
        cache.zero_()
    k, v = engine.cache[0].unbind()
    q = torch.zeros((1, 1, engine.widths[0] // engine.d, engine.d),
                    dtype=k.dtype, device=k.device)
    append = torch.zeros_like(k[:, :1])
    for pos in [512, 4096, 8192]:
        position = torch.tensor([pos], device="cuda", dtype=torch.int32)
        slot = torch.zeros_like(position)
        def attention():
            return flash_attn_with_kvcache(q, k, v, k=append, v=append,
                                           cache_seqlens=position, cache_batch_idx=slot)
        graph = torch.cuda.CUDAGraph()
        attention()
        with torch.cuda.graph(graph):
            out = attention()
        actions = {"attention_one_layer": graph.replay}
        for name, graphs in [("baseline", engine.graphs), ("fused", engine.fused_graphs)]:
            decoder, inputs, _ = graphs[1]
            inputs[2].fill_(pos)
            actions[name] = decoder.replay
        samples = {key: [] for key in actions}
        for repeat in range(6):
            order = list(actions) if repeat % 2 == 0 else list(reversed(actions))
            for key in order:
                samples[key].append(measure(actions[key], args.iterations))
        print(json.dumps({"position": pos, "gpu_ms": samples,
                          "median_ms": {k: median(v) for k, v in samples.items()}}), flush=True)


if __name__ == "__main__":
    main()
