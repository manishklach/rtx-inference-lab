"""Plot per-burst client measurements and medians for the v0.7.0 transport experiments."""
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parent
EXPERIMENTS = DOCS.parent / "experiments"


def plot(folder, groups, blocks, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained")
    for row, (key, label) in enumerate(groups):
        summaries = [
            json.loads((folder / f"block-{b:02}" / key / "binary-burst-1.json").read_text())["summary"]
            for b in range(1, blocks + 1)
        ]
        for ax, values in zip(axes, ([s["output_throughput"] for s in summaries],
                                     [s["itl_ms"]["p99"] for s in summaries])):
            offsets = [row + (i - (blocks-1)/2)*.05 for i in range(blocks)]
            ax.scatter(values, offsets, color="#74a3ad", s=23)
            ax.scatter(median(values), row, color="#193c57", marker="D", s=48)
    for ax, heading in zip(axes, ("Client output (tokens/s)", "Client p99 inter-token gap (ms)")):
        ax.set_yticks(range(len(groups)), [label for _, label in groups])
        ax.set_ylim(len(groups)-.55, -.5)
        ax.set_xlim(left=0)
        ax.grid(axis="x",alpha=.2)
        ax.set_axisbelow(True)
        ax.set_title(heading)
    fig.suptitle(title + "  |  dots: bursts, diamonds: medians")
    fig.savefig(DOCS / filename,dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(EXPERIMENTS/"v07/results/confirmation",
         [("wave-fifo-warm-off","Cache off"),("wave-fifo-warm-on","Cache on"),
          ("wave-prefix-warm-on","Cache on + prefix/PTY")],6,
         "RTX 3090 confirmation","rtx-v07-confirmation.png")
    plot(EXPERIMENTS/"mi300x/results",
         [(f"{a}-{b}", f"{a.title()} / {b.upper() if b=='pty' else b}")
          for a in ("literal","prefix") for b in ("pipe","pty")],4,
         "MI300X with primed vLLM","mi300x-transport.png")
