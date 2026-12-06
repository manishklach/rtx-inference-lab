"""Plot remote client latency gates for each measured HTTP request."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax, name, title in zip(
    axes,
    ["v011", "diverse", "public-issues"],
    ["8K code answer", "Four application prompts", "32 public issues"],
):
    rows = json.loads((ROOT / name / "requests.json").read_text())
    for arm, color in [("control", "#345a95"), ("candidate", "#aa5b2c")]:
        selected = [r for r in rows if r.get("arm", "control") == arm]
        if not selected:
            continue
        ax.scatter(
            [r["ttft_ms"] for r in selected],
            [r["gap_p99_ms"] for r in selected],
            color=color,
            alpha=0.7,
            s=18,
            label="Scalar" if arm == "control" else "Suffix",
        )
    ax.axvline(635, color="gray", ls="--", lw=1)
    ax.axhline(54, color="gray", ls="--", lw=1)
    ax.set(
        xlabel="Client time to first token (ms)",
        title=title,
        xlim=(0, None),
        ylim=(0, None),
    )
    ax.legend(fontsize=8)
axes[0].set_ylabel("Client p99 inter-token gap (ms)")
fig.savefig(ROOT / "client-qualification.png", dpi=160)
