"""Independent teacher-forced BF16 check on the first eight tokens of every burst output."""
import json
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/tmp/final")
from bench.datasets import random_dataset


@torch.inference_mode()
def main():
    lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).cuda().eval()
    trace = random_dataset(100, 512, 128, 0.8, 0)
    report = {}
    for path in sys.argv[1:]:
        outputs = json.loads(Path(path).read_text())["tokens"]
        matches = total = exact = 0
        for request, tokens in zip(trace, outputs, strict=True):
            prefix = tokens[:8]
            ids = torch.tensor([request.prompt_ids + prefix[:-1]], device="cuda")
            logits = lm(ids, use_cache=False, logits_to_keep=len(prefix)).logits
            predicted = logits.argmax(-1)[0].tolist()
            matches += sum(a == b for a, b in zip(prefix, predicted))
            total += len(prefix)
            exact += predicted == prefix
        report[Path(path).stem] = dict(matches=matches, total=total, exact_requests=exact)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
