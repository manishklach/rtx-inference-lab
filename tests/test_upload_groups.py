import itertools
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments" / subdir) for subdir in ("upload", "v02", "v03")]
from burst_policy import pack_shared_group
from rtx_benchmark import shared_prefix_dataset
from upload_groups import FirstCopy, HEADER, packets
from wire import unpack_rows


class UploadGroupsTest(unittest.TestCase):
    def test_any_three_lanes_reconstruct_all_requests(self):
        rows = shared_prefix_dataset(100, 384, 128, 128, .8, 0)
        frames = packets(rows, 0, pack_shared_group)
        for lanes in itertools.permutations(range(4), 3):
            accepted = FirstCopy()
            delivered = []
            for lane in lanes:
                for frame in (frames[lane], frames[(lane+1) % 4]):
                    if accepted.accept(*HEADER.unpack_from(frame)):
                        delivered.extend(unpack_rows(frame[HEADER.size:]))
            self.assertEqual(sorted(delivered, key=lambda r: r.req_id), rows)
            self.assertTrue(accepted.accept(1, 0))
            self.assertFalse(accepted.accept(0, 1))


if __name__ == "__main__":
    unittest.main()
