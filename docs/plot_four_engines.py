"""Regenerate the four-engine release figures from the 128 shared-prefix traces."""
import json
import sys
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT / "experiments/comparison"))
from compare import ENGINES, metrics
from rtx_benchmark import shared_prefix_dataset

LABELS = ["Lab shortest-first", "Lab large initial prefill", "vLLM", "SGLang"]
PANELS = ["Output tokens/s (higher is better)", "Median TTFT, ms (lower is better)",
          "p99 TTFT, ms (lower is better)", "p99 inter-token gap, ms (lower is better)"]
COLORS = ["#718497", "#087562"]


def main():
    rows = shared_prefix_dataset(100, 384, 128, 128, 0.8, 0)
    data = ROOT / "experiments/comparison/results/rtx3090-shared"
    for state, title in [("cold", "Cold prefix"), ("warm", "Primed prefix")]:
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
        fig.subplots_adjust(left=.15, right=.98, top=.81, bottom=.08, hspace=.54, wspace=.63)
        for i, engine in enumerate(ENGINES):
            for j, mode in enumerate(["off", "on"]):
                trials = []
                for block in range(1, 9):
                    path = data / f"block-{block:02}" / f"{state}-{mode}" / engine / "binary-burst-1.json"
                    trials.append(metrics(json.loads(path.read_text()), rows))
                for k, ax in enumerate(axes.flat):
                    value = median(run[k] for run in trials)
                    bar = ax.barh(i + (j - .5) * .34, value, height=.3, color=COLORS[j])
                    ax.bar_label(bar, labels=[f"{value:,.0f}"], padding=3, fontsize=9)
        for ax, heading in zip(axes.flat, PANELS):
            ax.set_title(heading, loc="left", fontsize=12)
            ax.set_yticks(range(4), LABELS)
            ax.invert_yaxis()
            ax.set_xlim(0, ax.get_xlim()[1] * 1.14)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", alpha=.15)
            ax.set_axisbelow(True)
        fig.suptitle(f"{title}  |  Qwen3-0.6B on one RTX 3090", fontsize=19, y=.98)
        fig.legend(handles=[Patch(color=c, label=f"Cache {m}") for c, m in zip(COLORS, ["off","on"])],
                   loc="upper center", bbox_to_anchor=(.5,.935), ncol=2, frameon=False)
        fig.savefig(DOCS / f"four-engine-{state}.png", dpi=150, bbox_inches="tight", pad_inches=.18)
        plt.close(fig)


if __name__ == "__main__":
    main()
