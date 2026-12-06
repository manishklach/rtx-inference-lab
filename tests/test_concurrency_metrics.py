"""Check aggregate, active decode and per-user timing on known timestamps."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments/concurrency"))
from run import measure
from rtx_benchmark import RequestRecord


class ConcurrencyMetrics(unittest.TestCase):
    def test_sequential_requests_have_separate_first_token_waits(self):
        records = [RequestRecord(0,10,0,[1,1.5,2]),RequestRecord(1,10,2,[3,3.25,3.5])]
        aggregate, pooled, user_decode, user_e2e, p95, p99 = measure(records)
        self.assertAlmostEqual(aggregate,6/3.5)
        self.assertAlmostEqual(pooled,4/1.5)
        self.assertEqual(user_decode,3)
        self.assertEqual(user_e2e,1.75)
        self.assertEqual((p95,p99),(500,500))
