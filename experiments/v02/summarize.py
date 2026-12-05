"""Rebuild the decision audit CSV and aggregate the fixed-configuration trials."""

import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def load(name):
    return json.loads((DATA / name).read_text())


def main():
    cases = load("divergences.json")
    huang = {
        name: load(name + ".json")
        for name in (
            "huang-logits",
            "huang-eager",
            "huang-logits-group1",
            "huang-logits-group8",
        )
    }
    records = []
    for c in cases:
        ref = c["single_fp32"]
        decisions = {k: v["winner"] for k, v in c.items() if isinstance(v, dict)}
        decisions.update({k: v[str(c["request"])]["winner"] for k, v in huang.items()})
        records.append(
            dict(
                request=c["request"],
                zero_based_step=c["step"],
                archived_dense=c["ours"],
                archived_huang=c["final"],
                fp32_dense_rank=ref["ranks"][0],
                fp32_huang_rank=ref["ranks"][1],
                fp32_dense_minus_huang=ref["ours_minus_final"],
                dense_bf16_maxima=c["batch_cached"]["maxima"],
                controls_recovering_huang=" ".join(
                    k for k, id_ in decisions.items() if id_ == c["final"]
                ),
                **decisions,
            )
        )
    with (ROOT / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for name in ["fine-buckets", "confirmation"]:
        traces = [
            json.loads(p.read_text()) for p in (DATA / name).glob("binary-burst-*.json")
        ]
        if traces:
            rates = [t["summary"]["output_throughput"] for t in traces]
            print(
                name,
                dict(
                    trials=len(rates),
                    hits=sum(v >= 3000 for v in rates),
                    median=median(rates),
                    minimum=min(rates),
                    maximum=max(rates),
                ),
            )


if __name__ == "__main__":
    main()
