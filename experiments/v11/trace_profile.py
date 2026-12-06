"""Compare early and late intervals on both clocks in the published raw traces."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "long_answers" / "results"


def window(chunks, start, end, clock):
    times = [chunk[clock] for chunk in chunks for _ in chunk[2]]
    left = max(0, start - 2)
    right = end - 1
    return (right - left) / (times[right] - times[left])


for model, prompt in [("qwen", "code"), ("inkling", "prose")]:
    traces = [json.loads(path.read_text())["chunks"]
              for path in sorted((ROOT / model).glob(f"{prompt}-*.json"))]
    for start, end in [(1, 1000), (7001, 8000), (7193, 8192)]:
        rates = [median(window(t, start, end, clock) for t in traces)
                 for clock in (0, 1)]
        print(f"{model} {prompt} {start}-{end} client={rates[0]:.2f} worker={rates[1]:.2f}")
