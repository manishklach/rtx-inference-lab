import unittest

from experiments.v12.report import measure


class GeneralizationMetricsTests(unittest.TestCase):
    def trace(self, n):
        return {"chunks": [[(i+1)/100, (i+1)/200, [i % 7]] for i in range(n)],
                "finish": "length", "output_tokens": n}

    def test_tail_starts_one_token_before_window(self):
        _, row = measure(self.trace(1001))
        self.assertAlmostEqual(row["tail_tps"], 100)
        self.assertAlmostEqual(row["worker_tail_tps"], 200)
        self.assertAlmostEqual(row["ttft_ms"], 10)
        self.assertAlmostEqual(row["p99_ms"], 10)

    def test_short_output_and_prior_five_token_sequences(self):
        _, row = measure(self.trace(12))
        self.assertIsNone(row["tail_tps"])
        self.assertEqual(row["tail_repeat_pct"], 12.5)
        self.assertEqual(row["calls"], 0)

    def test_rejects_incomplete_trace(self):
        trace = self.trace(12)
        trace["output_tokens"] += 1
        with self.assertRaises(ValueError):
            measure(trace)
