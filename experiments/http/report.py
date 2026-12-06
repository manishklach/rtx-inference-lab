"""Regenerate the HTTP experiment narrative tables from scored raw traces."""

import csv
import gzip
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(folder, name):
    return json.loads((ROOT / folder / name).read_text())


def main():
    text = [
        "# Serving Qwen3-0.6B over HTTP on one RTX 3090",
        "A remote Windows client issued one greedy chat request at a time over an SSH-forwarded HTTP connection. "
        "The scalar and suffix model IDs shared a warmed serial decoder on a Community RTX 3090 (24 GiB, driver 580.65.06) and an AMD EPYC 7663 host. "
        "The image used PyTorch 2.8.0+cu128, Transformers 4.57.6, FlashAttention 2.8.3, FastAPI 0.165.2 and Uvicorn 0.55.0. "
        "Start-up and model loading were outside the client timer. The timer includes the first HTTP connection for each campaign. "
        "Per-token timing uses the optional emitted token-ID field, including IDs whose decoded text is empty.",
        "## Archived and fresh four-pair results",
        "The installed CPU replay scored the v0.11 SSH traces at 242.0 versus 646.4 final-1K tok/s, four exact pairs and one joint pass. "
        "The fresh HTTP benchmark compared both arms against the archived answer, including all 8,192 token IDs and decoded text.",
    ]
    r = read("v011", "report.json")
    text.append(
        f"On remote HTTP, final-1K speed was **{r['control']['last_1000_tps']:.1f} versus {r['candidate']['last_1000_tps']:.1f} tok/s** "
        f"(scalar then suffix). {r['exact_pairs']}/4 pairs were exact, and {r['joint_passes']}/4 met the relative TTFT and p99-gap gates as well as the throughput goal. "
        "Loopback smoke results are recorded separately because the client ran on the GPU host."
    )
    text.append("## Remote client results")
    table = [
        "| Workload | Arm | Requests | Exact | TTFT ms | p99 gap ms | End-to-end tok/s | Exact and within both gates | Qualified per timed $ | Board W | J/output token |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["v011", "diverse", "public-issues"]:
        result = read(name, "report.json")
        watts = read(name, "energy.json")["summary"]
        arms = result.get("http", {"control": result})
        for arm, a in arms.items():
            dollars = a.get(
                "qualified_per_timed_compute_dollar",
                a.get("qualified_per_campaign_dollar"),
            )
            table.append(
                f"| {name} | {arm} | {a['requests']} | {a['exact']} | {a['ttft_ms']:.1f} | {a['gap_p99_ms']:.1f} | "
                f"{a['end_to_end_tps']:.1f} | {a['qualified']} | {dollars:,.0f} | {watts[arm]['mean_watts']:.1f} | {watts[arm]['joules_per_generated_token']:.2f} |"
            )
    text.append("\n".join(table))
    text.append(
        "Latencies and throughput are medians of per-request metrics. A qualified request is exact, has TTFT at most 635 ms and p99 gap below 54 ms. "
        "Energy integrates the sampled GPU board draw over each request's server-side decode and prefill window. "
        "The timed compute rate was $0.22/hour. Paired arms use the sum of their HTTP request durations for dollar estimates. The public-issue result uses its whole campaign duration. "
        "The full lease also included setup, reference generation and idle time. These timed dollar rates do not predict multi-user capacity."
    )
    text.append(
        "![Remote client latency thresholds across three workloads](client-qualification.png)"
    )
    text.append("## Four application prompts, 32 pairs")
    text.append(
        "Each prompt appeared eight times per arm. Exactness means matching all IDs, text and finish reason against a separate v0.12 scalar trace. "
        "Eligibility for suffix verification starts at output token 6,800. Shorter answers exercise the scalar path in both arms."
    )
    rows = read("diverse", "requests.json")
    small = [
        "| Prompt | Median output tokens (scalar / suffix) | Median output tok/s (scalar / suffix) | Exact and within gates (scalar / suffix) |",
        "|---|---:|---:|---:|",
    ]
    for prompt in dict.fromkeys(r["prompt"] for r in rows):
        groups = [
            [r for r in rows if r["prompt"] == prompt and r["arm"] == arm]
            for arm in ("control", "candidate")
        ]
        n = [median(r["tokens"] for r in g) for g in groups]
        speed = [median(r["end_to_end_tps"] for r in g) for g in groups]
        good = [sum(r["qualified"] for r in g) for g in groups]
        small.append(
            f"| {prompt} | {n[0]:,.0f} / {n[1]:,.0f} | {speed[0]:.1f} / {speed[1]:.1f} | {good[0]}/8 / {good[1]}/8 |"
        )
    text.append("\n".join(small))
    text.append(
        "All four qualifying suffix-enabled requests were two railway-planner and two archive-story responses. These finished before the 6,800-token activation point. The pass-count difference cannot be attributed to verified draft tokens on these requests."
    )
    text.append("## Independent output check on 32 public issues")
    issues = read("public-issues", "report.json")
    text.append(
        f"The scalar server matched Transformers BF16 greedy SDPA on **{issues['exact']}/32** outputs. Each input contained a real issue description and requested a diagnosis and regression test. "
        "The sample included 22 SymPy issues, six Matplotlib issues and four scikit-learn issues. The cap was 256 generated tokens. "
        "This checks decoder agreement. Task resolution would require running patches and tests. The per-request file records the first differing token in every disagreement. "
        "[Issues, metrics and reference](public-issues/) · [Pinned SWE-bench Lite source](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/tree/6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2)"
    )
    intervals = []
    for path in (ROOT / "public-issues").glob("*.json.gz"):
        with gzip.open(path, "rt") as f:
            times = json.load(f)["times"]
        intervals.append([1000 * (b - a) for a, b in zip(times, times[1:])])
    max_gaps = [max(g) for g in intervals]
    sub_ms = sum(v < 1 for g in intervals for v in g) / sum(map(len, intervals))
    text.append(
        f"Short issue responses arrived in clusters. {100*sub_ms:.1f}% of consecutive ID timestamps were less than 1 ms apart, yet {sum(x>54 for x in max_gaps)}/{len(max_gaps)} requests had at least one pause above 54 ms. "
        f"The median per-request **maximum** gap was {median(max_gaps):.1f} ms. A short response can meet the p99 gate while containing a long visible pause."
    )
    with gzip.open(ROOT / "power-limits.csv.gz", "rt") as f:
        caps = [float(r[1]) for r in csv.reader(f)]
    text.append("## Hardware variation and reproduction")
    text.append(
        f"The rented card reported a 310 W limit during an early check and 211 W at a later check. Continuous cap logging began after that change and subsequently recorded {min(caps):.0f} to {max(caps):.0f} W. "
        "Board power was sampled throughout the timed requests at nominal 200 ms intervals. A changing power cap, a single host/network path and eight repetitions per authored prompt limit timing comparisons. "
        "[Power samples](board-power.csv.gz) · [Later cap readings](power-limits.csv.gz)"
    )
    text.append(
        "The CLI can re-score the HTTP and energy logs without a GPU. The public-issue reference file contains IDs and text produced independently by Transformers. "
        "Regenerate the figure with plot.py and these tables with report.py from this directory. "
        "[Install, serve and reproduce](../../docs/replay-and-serve.md) · [8K remote traces](v011/) · [32 paired trials](diverse/) · [Single-command on-pod smoke](loopback-smoke/)"
    )
    lease = read(".", "lease.json")
    text.append(
        f"The pod ran approximately {lease['compute_seconds_estimate']/60:.1f} minutes through termination, an estimated compute charge of ${lease['compute_usd_estimate']:.3f} at the quoted rate. This includes provisioning, validation and reference generation. Runpod acknowledged deletion and a subsequent lookup returned 404. [Lease timing](lease.json)"
    )
    (ROOT / "README.md").write_text("\n\n".join(text) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
