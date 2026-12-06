"""Score two fresh Qwen code traces against each other and the release output."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(path):
    trace = json.loads(path.read_text())
    ids = [token for _, _, group in trace["chunks"] for token in group]
    times = [t for t, _, group in trace["chunks"] for _ in group]
    if len(ids) != 8192 or trace["finish"] != "length":
        raise ValueError(f"Incomplete code trial: {path}")
    return trace, ids, {"last_1000_tps": 1000 / (times[-1] - times[-1001]),
                        "ttft_ms": 1000 * times[0],
                        "gap_p99_ms": float(np.percentile(np.diff(times) * 1000, 99))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    refpath = Path(__file__).resolve().parents[1] / "long_answers/results/qwen/code-1.json"
    reference, expected, _ = score(refpath)
    output = []
    passed = True
    for path in (args.control, args.candidate):
        trace, ids, metrics = score(path)
        exact = (ids == expected and trace["text"] == reference["text"]
                 and trace["prompt_sha256"] == reference["prompt_sha256"])
        passed &= exact
        output.append(dict(path=str(path), exact=exact, **metrics))
    control, candidate = output
    passed &= (candidate["last_1000_tps"] > 300
               and candidate["ttft_ms"] <= control["ttft_ms"]
               and candidate["gap_p99_ms"] <= control["gap_p99_ms"])
    print(json.dumps({"runs": output, "pair_pass": passed}, indent=2))


if __name__ == "__main__":
    main()
