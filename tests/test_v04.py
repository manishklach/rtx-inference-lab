"""Audit the three-policy confirmation from individual client timestamps and IDs."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
# Other tests import the repository's bench.py. Load the upstream bench package
# in an isolated module namespace so discovery order cannot select the wrong one.
with patch.dict(sys.modules), patch.object(sys, "path", [str(ROOT / "huang-reference"), *sys.path]):
    sys.modules.pop("bench", None)
    from bench.datasets import random_dataset
    from bench.metrics import percentile


class BurstConfirmation(unittest.TestCase):
    def test_confirmation(self):
        runs = sorted((json.loads(p.read_text()) for p in
                       (ROOT / "experiments/v04/results/wave-confirmation").glob("binary-*.json")),
                      key=lambda run: run["trial"])
        prompts = random_dataset(100, 512, 128, 0.8, 0)
        self.assertEqual(len(runs), 18)
        for run in runs:
            s = run["summary"]
            first, gaps = [], []
            self.assertEqual(sorted(r["req_id"] for r in run["records"]), list(range(100)))
            for r in run["records"]:
                req = prompts[r["req_id"]]
                ids, times = run["tokens"][req.req_id], r["token_times"]
                self.assertEqual(r["prompt_len"], len(req.prompt_ids))
                self.assertEqual(r["arrival_time"], 0)
                self.assertEqual(len(ids), len(times))
                self.assertGreater(len(ids), 0)
                self.assertLessEqual(len(ids), req.max_tokens)
                if len(ids) < req.max_tokens:
                    self.assertIn(ids[-1], (151643, 151645))
                self.assertEqual(times, sorted(times))
                first.append(1000 * times[0])
                gaps.extend(1000*(b-a) for a,b in zip(times, times[1:]))
            self.assertAlmostEqual(percentile(first, 99), s["ttft_ms"]["p99"])
            self.assertAlmostEqual(percentile(gaps, 99), s["itl_ms"]["p99"])
            total = sum(map(len, run["tokens"]))
            self.assertAlmostEqual(total/s["duration_s"], s["output_throughput"])
        orders = {tuple(r["policy"] for r in runs[i:i+3]) for i in range(0, 18, 3)}
        self.assertEqual(len(orders), 6)
        for order in orders:
            self.assertEqual(set(order), {"baseline", "mix4096-upload", "wave-fifo"})
