import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("v02", "v03", "v08"):
    sys.path.insert(0, str(ROOT / "experiments" / folder))
from burst_policy import pack_shared_group
from tls_return import first_frames
from wire import read, send, unpack_rows
from rtx_benchmark import Request


class DeliveryTest(unittest.TestCase):
    def test_shared_group(self):
        shared = list(range(384))
        for alternate in (shared, [7] * 384, [3]):
            rows = [Request(1, shared + [6], 8), Request(2, alternate + [9], 17)]
            frame = pack_shared_group(rows)
            self.assertEqual(frame[0] == 127, shared == alternate)
            self.assertEqual(unpack_rows(frame), rows)

    def test_ordered_release(self):
        events = [b"E" + bytes([i]) for i in range(17)]
        for stripes, copies in ((1, 3), (4, 1), (6, 2)):
            streams = []
            for lane in range(stripes * copies):
                stream = io.BytesIO()
                for frame in events[lane % stripes::stripes] + [b"T"]:
                    send(stream, frame)
                stream.seek(0)
                streams.append(stream)
            self.assertEqual(list(first_frames(streams, read, stripes)), events + [b"T"])


if __name__ == "__main__":
    unittest.main()
