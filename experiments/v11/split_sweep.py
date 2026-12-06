"""Time split-KV configurations with a layer-sized BF16 cache on the 3090."""
import json
from statistics import median

import torch
from flash_attn import flash_attn_with_kvcache
from profile_gpu import measure


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    def random(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    q = random((1, 1, 16, 128))
    k, v = [random((1, 10240, 8, 128)) for _ in range(2)]
    append = random((1, 1, 8, 128))
    position = torch.tensor([8192], device="cuda", dtype=torch.int32)
    slot = torch.zeros_like(position)
    graphs = {}
    for splits in (0, 1, 2, 4, 8, 16, 32, 64, 128):
        def attn():
            return flash_attn_with_kvcache(q, k, v, k=append, v=append, cache_seqlens=position,
                                           cache_batch_idx=slot, num_splits=splits)
        attn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = attn()
        graphs[splits] = (graph, output)
    samples = {n: [] for n in graphs}
    for i in range(6):
        for n in (list(graphs) if i % 2 == 0 else reversed(graphs)):
            samples[n].append(measure(graphs[n][0].replay, 64))
    for n, (_, out) in graphs.items():
        print(json.dumps(dict(splits=n, median_ms=median(samples[n]), samples=samples[n],
                              different_values=int((out != graphs[0][1]).sum()))))


if __name__ == "__main__":
    main()
