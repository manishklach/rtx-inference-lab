"""Golden workload fingerprints from Huang's pinned rung-10-compile reference."""
import hashlib
import json
import unittest

from rtx_benchmark import random_dataset, shared_prefix_dataset


class WorkloadCompatibility(unittest.TestCase):
    def test_reference_fingerprints(self):
        cases = [
            (random_dataset(100, 512, 128, 0.8, 0),
             "178f84fbb9f33035292b374502bc0b7db412036336e6e1c802b0ff24bee911eb"),
            (random_dataset(1, 512, 128, 0.8, 77),
             "6ba501f8b3d16e6c0753c86b9f3224b1fc1688d3e4c4766627480481d2ac1f49"),
            (shared_prefix_dataset(100, 384, 128, 128, 0.8, 0),
             "dccbac88a642c4f50a8cf92d16e83e583dde3f9cce005f598a7de2ff65fc2b2a"),
        ]
        for rows, expected in cases:
            payload = json.dumps([vars(row) for row in rows], separators=(",", ":"))
            self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), expected)
