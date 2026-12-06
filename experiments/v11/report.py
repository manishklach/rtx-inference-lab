"""Build the v0.11 report from committed traces and fixed-position GPU profiles."""
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def trace_stats(path, reference):
    data = json.loads(path.read_text())
    ref = json.loads(reference.read_text())
    def ids(d):
        return [token for _, _, group in d["chunks"] for token in group]
    tokens = ids(data)
    if len(tokens) != 8192:
        raise ValueError(f"Incomplete trace {path}")
    times = np.array([t for t, _, group in data["chunks"] for _ in group])
    worker_times = np.array([w for _, w, group in data["chunks"] for _ in group])
    return dict(trial=path.parent.name, repeat=path.stem, tokens=len(tokens),
                exact=(tokens == ids(ref) and data["text"] == ref["text"]
                       and data["prompt_sha256"] == ref["prompt_sha256"]),
                last_1k_tps=1000/(times[-1]-times[-1001]), ttft_ms=1000*times[0],
                gap_p99_ms=np.percentile(1000*np.diff(times), 99),
                e2e_tps=len(times)/times[-1],
                worker_last_1k_tps=1000/(worker_times[-1]-worker_times[-1001]),
                worker_ttft_ms=worker_times[0]*1000,
                worker_gap_p99_ms=np.percentile(1000*np.diff(worker_times),99),
                first_divergent_id=next((i for i,(a,b) in enumerate(zip(tokens, ids(ref)),1)
                                         if a != b), ""))


def main():
    ref = HERE.parent / "long_answers/results"
    rows = []
    for path in sorted((HERE/"results").glob("*/*.json")):
        model = "inkling" if path.parent.name.startswith("inkling") else "qwen"
        prompt = path.name.split("-")[0]
        rows.append(trace_stats(path, ref/model/(prompt+"-1.json")))
    with (HERE/"trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        trial = row["trial"].rsplit("-",1)[0] if row["trial"][-1].isalpha() else row["trial"]
        groups.setdefault(trial, []).append(row)
    for key, group in groups.items():
        print(key, len(group), all(row["exact"] for row in group),
              *(round(median(row[col] for row in group), 2)
                for col in ["last_1k_tps", "ttft_ms", "gap_p99_ms", "e2e_tps"]))
    by_trial = {r["trial"]: r for r in rows if r["trial"].startswith(("control-", "suffix-"))}
    pairs = []
    fig2, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    metrics = ["last_1k_tps", "ttft_ms", "gap_p99_ms"]
    for suffix, control in zip("ABCD", "CDEF"):
        if "suffix-"+suffix not in by_trial or "control-"+control not in by_trial:
            continue
        base, candidate = by_trial["control-"+control], by_trial["suffix-"+suffix]
        passed = (candidate["exact"] and base["exact"] and candidate["last_1k_tps"] > 300
                  and candidate["ttft_ms"] <= base["ttft_ms"]
                  and candidate["gap_p99_ms"] <= base["gap_p99_ms"])
        pair = dict(control=base["trial"], candidate=candidate["trial"], joint_pass=passed)
        for ax, metric in zip(axes, metrics):
            pair["delta_"+metric] = candidate[metric] - base[metric]
            ax.plot([0,1], [base[metric], candidate[metric]], "o-", label=suffix)
        pairs.append(pair)
    for ax, label in zip(axes, ["Final 1K output tok/s", "Time to first token (ms)",
                                "p99 inter-token gap (ms)"]):
        ax.set(xticks=[0,1], xticklabels=["Control","Suffix"], ylabel=label)
    axes[0].axhline(300, color="black", lw=1, ls="--")
    if pairs:
        axes[0].legend(title="Pair", fontsize=7)
        fig2.savefig(HERE/"paired-client.png", dpi=160)
        with (HERE/"paired.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=pairs[0])
            writer.writeheader()
            writer.writerows(pairs)
    profile = [json.loads(s) for s in (HERE/"gpu-profile.jsonl").read_text().splitlines()]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, label in [("baseline", "Full baseline decoder"),
                       ("attention_one_layer", "One attention layer × 28 (estimate)")]:
        factor = 28 if key.startswith("attention") else 1
        ax.plot([p["position"] for p in profile],
                [factor*p["median_ms"][key] for p in profile], "o-", label=label)
    ax.set(xlabel="KV cache position", ylabel="CUDA milliseconds per step", ylim=(0,None))
    ax.legend(fontsize=8)
    for label, group in groups.items():
        bx.scatter([label]*len(group), [row["last_1k_tps"] for row in group])
    bx.axhline(300, color="black", ls="--", lw=1)
    bx.set(ylabel="Client tok/s in final 1,000 tokens")
    bx.tick_params(axis="x", labelrotation=24)
    fig.savefig(HERE/"late-decode.png", dpi=160)


if __name__ == "__main__":
    main()
