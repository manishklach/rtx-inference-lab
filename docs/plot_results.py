"""Regenerate the README figures from the committed measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ENGINES = ["base", "ours", "final"]
LABELS = ["Huang KV baseline", "Our dense decoder", "Huang final"]
COLORS = ["#3c627a", "#c47836", "#167560"]


def summary(name):
    record = json.loads((ROOT / f"qwen-{name}.json").read_text())
    return record.get("summary", record)


def panel(ax, values, title, unit):
    bars = ax.barh(LABELS, values, color=COLORS)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{v:,.1f}" for v in values], padding=4)
    ax.set_xlim(0, max(values) * 1.30)
    ax.set_xlabel(unit)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    for filename, panels in [
        ("throughput", [("On-pod burst", "worker-burst"), ("Client burst", "burst")]),
        ("latency", [("Median time to first token", "ttft_ms"), ("p99 inter-token gap", "itl_ms")]),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3), layout="constrained")
        for ax, (title, field) in zip(axes, panels):
            if filename == "throughput":
                values = [summary(f"{e}-{field}")["output_throughput"] for e in ENGINES]
                panel(ax, values, title, "Generated tokens/s")
                if field == "worker-burst":
                    ax.axvline(3000, linestyle=":", color="#374151")
            else:
                percentile = "p50" if field == "ttft_ms" else "p99"
                panel(ax, [summary(f"{e}-paced")[field][percentile] for e in ENGINES],
                      title, "Milliseconds at the streaming client")
        fig.savefig(DOCS / f"{filename}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
