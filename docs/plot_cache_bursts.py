"""Plot each matched cache-off/on burst from the archived 3090 traces."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/comparison"))
from compare import metrics
from rtx_benchmark import shared_prefix_dataset


def main():
    trace_dir = ROOT / "experiments/prefix/results/rtx3090/wave-fifo"
    rows = shared_prefix_dataset(100, 384, 128, 128, 0.8, 0)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    titles = ("Output throughput (tok/s)", "Median first-token wait (ms)",
              "p99 first-token wait (ms)", "p99 inter-token gap (ms)")
    for block in range(1, 9):
        for offset, state, color in [(0, "cold", "#156775"), (3, "warm", "#ae571f")]:
            pair = []
            for setting in ("off", "on"):
                path = trace_dir / f"block-{block:02}" / f"{state}-{setting}" / "binary-burst-1.json"
                pair.append(metrics(json.loads(path.read_text()), rows))
            for index, ax in enumerate(axes.flat):
                ax.plot([offset, offset + 1], [run[index] for run in pair],
                        color=color, marker="o", markersize=3, alpha=0.65)
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left")
        ax.set_xticks([0, 1, 3, 4], ["Cold off", "Cold on", "Primed off", "Primed on"])
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(ROOT / "docs/cache-bursts.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
