import json
import unittest
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[1]


class Measurements(unittest.TestCase):
    def test_qwen_client_traces(self):
        names = [f"{e}-{mode}" for e in ("base", "final", "ours") for mode in ("burst", "paced")]
        names += [f"final-pipeline-{i}" for i in (1, 2, 3)]
        for name in names:
            with self.subTest(name=name):
                data = json.loads((ROOT / f"qwen-{name}.json").read_text())
                summary = data["summary"]
                records = data["records"]
                self.assertEqual(len(records), 100)
                self.assertEqual([r["req_id"] for r in records], list(range(100)))
                self.assertEqual(sum(r["prompt_len"] for r in records), 50530)
                gaps, first_tokens = [], []
                for tokens, record in zip(data["tokens"], records, strict=True):
                    times = record["token_times"]
                    self.assertEqual(len(times), len(tokens))
                    self.assertEqual(times, sorted(times))
                    first_tokens.append((times[0] - record["arrival_time"]) * 1000)
                    gaps.extend((b-a)*1000 for a,b in zip(times, times[1:]))
                count = sum(map(len, data["tokens"]))
                self.assertEqual(count, summary["output_tokens"])
                self.assertAlmostEqual(count / summary["duration_s"], summary["output_throughput"])
                self.assertAlmostEqual(median(first_tokens), summary["ttft_ms"]["p50"])
                self.assertAlmostEqual(quantiles(gaps, n=100, method="inclusive")[-1], summary["itl_ms"]["p99"])

    def test_distilgpt2_rates(self):
        meta, *runs = json.loads((ROOT / "rtx3090-engine.json").read_text())["output"]
        count = meta["settings"]["requests"] * meta["settings"]["steps"]
        for row in runs:
            self.assertAlmostEqual(count / median(row["seconds"]), row["output_tok_s"])
