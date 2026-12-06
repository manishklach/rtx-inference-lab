"""Render v0.8.0 figures from the archived client and worker traces."""
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from confirm import ROOT, summary

results = Path(__file__).resolve().parent / "results"
groups = [
    ("Remote SSH", "confirmation/*/control/*.json", 4),
    ("Remote striped TLS", "confirmation/*/stripe12-mirror/*.json", 4),
    ("On-pod SSH", "loopback/*/*.json", 6),
]
colors = ["#606e83", "#007b85", "#75499a"]
runs = []
for name, pattern, expected in groups:
    rows = [summary(path) for path in sorted(results.glob(pattern))]
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} traces for {name}")
    runs.append(rows)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
for ax, metric, label in zip(axes, (0, 1, 3), ("Output tok/s", "Median TTFT (ms)", "Client p99 gap (ms)")):
    values = [median(row[metric] for row in rows) for rows in runs]
    bars = ax.bar(range(3), values, color=colors, width=.64)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=3)
    ax.set(xticks=range(3), xticklabels=["Remote\nSSH", "Remote\nstriped TLS", "On-pod\nSSH"], title=label, ylim=(0, max(values)*1.19))
    ax.spines[["right", "top"]].set_visible(False)
fig.suptitle("RTX 3090 delivery at concurrency 100  |  medians across bursts")
fig.savefig(ROOT / "docs/v08-placement.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
ax.axvspan(3500, 4600, ymin=0, ymax=54/300, color="#e4f2e8", zorder=0)
ax.axhline(54, color="#536456", ls="--", lw=1)
ax.axvline(3500, color="#536456", ls="--", lw=1)
for rows, (name, _, _), color, marker in zip(runs, groups, colors, ["s", "o", "^"]):
    ax.scatter([r[0] for r in rows], [r[3] for r in rows], label=f"{name} ({len(rows)} bursts)", color=color, marker=marker)
for i, r in enumerate(runs[1], 1):
    ax.annotate(f"B{i}", (r[0], r[3]), xytext=(6, 3), textcoords="offset points")
ax.set(xlim=(2900, 4600), ylim=(0, 300), xlabel="Client output throughput (tok/s)", ylabel="Client p99 inter-token gap (ms)", title="Each burst against the 3,500 tok/s and 54 ms targets")
ax.legend(loc="upper right")
fig.savefig(ROOT / "docs/v08-bursts.png", dpi=160)
