from pathlib import Path
from statistics import median

from experiments.v11.compare import score

ROOT = Path(__file__).resolve().parent.parent / "experiments"


def summarize(pairs):
    metrics = ("last_1000_tps", "ttft_ms", "gap_p99_ms")

    def arm_medians(arm):
        result = {}
        for key in metrics:
            values = [p[arm][key] for p in pairs if p[arm][key] is not None]
            result[key] = median(values) if values else None
        return result

    return {
        "pairs": len(pairs),
        "exact_pairs": sum(p["exact"] for p in pairs),
        "joint_passes": sum(
            p["exact"]
            and (p["candidate"]["last_1000_tps"] or 0) > 300
            and all(
                p["candidate"][k] is not None
                and p["control"][k] is not None
                and p["candidate"][k] <= p["control"][k]
                for k in metrics[1:]
            )
            for p in pairs
        ),
        **{arm: arm_medians(arm) for arm in ("control", "candidate")},
        "trials": pairs,
    }


def replay():
    reference, expected_ids, _ = score(ROOT / "long_answers/results/qwen/code-1.json")
    pairs = []
    for suffix, control in zip("ABCD", "CDEF"):
        row = {"exact": True}
        for arm, name in (
            ("control", "control-" + control),
            ("candidate", "suffix-" + suffix),
        ):
            trace, ids, row[arm] = score(ROOT / "v11/results" / name / "code-1.json")
            row["exact"] &= (
                ids == expected_ids
                and trace["text"] == reference["text"]
                and trace["prompt_sha256"] == reference["prompt_sha256"]
            )
        pairs.append(row)
    return summarize(pairs)
