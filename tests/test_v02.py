"""CPU-only audit of archived decision cases, transport framing, and output traces."""

import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/v02/results"
spec = importlib.util.spec_from_file_location("v02_wire", RESULTS.parent / "wire.py")
wire = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wire)


class Transport(unittest.TestCase):
    def test_frame_round_trip_and_truncation(self):
        stream = io.BytesIO()
        wire.send(stream, b"abc")
        stream.seek(0)
        self.assertEqual(wire.read(stream), b"abc")
        self.assertIsNone(wire.read(stream))
        with self.assertRaises(EOFError):
            wire.read(io.BytesIO(stream.getvalue()[:-1]))

    def test_prompt_round_trip(self):
        # Imported as a subprocess because the DistilGPT2 module and the upstream
        # scheduler package both export the name "bench".
        import subprocess

        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path[:0]=['huang-reference','experiments/v02']; "
                "from bench.datasets import random_dataset; from wire import pack_rows,unpack_rows; "
                "rows=random_dataset(8,512,128,0.8,0); assert rows == unpack_rows(pack_rows(rows))",
            ],
            cwd=ROOT,
            check=True,
        )


class Experiments(unittest.TestCase):
    def test_first_divergences(self):
        ours, final = [
            json.loads((ROOT / f"qwen-{name}-burst.json").read_text())["tokens"]
            for name in ("ours", "final")
        ]
        cases = json.loads((RESULTS / "divergences.json").read_text())
        self.assertEqual(
            {i for i, (a, b) in enumerate(zip(ours, final)) if a != b},
            {c["request"] for c in cases},
        )
        for c in cases:
            i, j = c["request"], c["step"]
            self.assertEqual(ours[i][:j], final[i][:j])
            self.assertEqual([ours[i][j], final[i][j]], [c["ours"], c["final"]])
            self.assertEqual(c["batch_cached"]["winner"], c["ours"])

    def test_streaming_measurements(self):
        from itertools import chain

        for p in chain(RESULTS.rglob("binary-*.json"), RESULTS.glob("qwen-*.json")):
            r = json.loads(p.read_text())
            if "records" not in r:
                continue
            with self.subTest(trace=p.name):
                summary = r["summary"]
                self.assertEqual(len(r["records"]), 100)
                self.assertEqual(summary["input_tokens"], 50530)
                gaps, ttft = [], []
                for i, (row, ids) in enumerate(
                    zip(r["records"], r["tokens"], strict=True)
                ):
                    times = row["token_times"]
                    self.assertEqual(row["req_id"], i)
                    self.assertEqual(len(times), len(ids))
                    self.assertEqual(times, sorted(times))
                    ttft.append((times[0] - row["arrival_time"]) * 1000)
                    gaps.extend((b - a) * 1000 for a, b in zip(times, times[1:]))
                count = sum(map(len, r["tokens"]))
                self.assertEqual(count, summary["output_tokens"])
                self.assertAlmostEqual(
                    count / summary["duration_s"], summary["output_throughput"]
                )
                self.assertAlmostEqual(median(ttft), summary["ttft_ms"]["p50"])
                self.assertAlmostEqual(
                    quantiles(gaps, n=100, method="inclusive")[-1],
                    summary["itl_ms"]["p99"],
                )
