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

    def test_two_bursts_share_all_striped_readers(self):
        stripes = 3
        bursts = [[b"E" + bytes([i]) for i in range(n)] for n in (7, 11)]
        streams = [io.BytesIO() for _ in range(2 * stripes)]
        for events in bursts:
            for lane, stream in enumerate(streams):
                for frame in events[lane % stripes::stripes] + [b"T"]:
                    send(stream, frame)
        for stream in streams:
            stream.seek(0)
        for events in bursts:
            self.assertEqual(list(first_frames(streams, read, stripes)), events + [b"T"])
        self.assertTrue(all(stream.read() == b"" for stream in streams))

    def test_first_and_previous_copies_preserve_burst_framing(self):
        import struct
        streams = [io.BytesIO() for _ in range(4)]
        bursts = [[b"B" + bytes([i]) for i in range(n)] for n in (9, 14)]
        for events in bursts:
            for lane, stream in enumerate(streams):
                if lane % 2:
                    send(stream, b"F" + events[0])
                for i in range(lane % 2, len(events), 2):
                    packet = events[i]
                    if i:
                        previous = events[i-1]
                        packet = b"R" + struct.pack("<I", len(previous)) + previous + packet
                    send(stream, packet)
                send(stream, b"T")
        for stream in streams:
            stream.seek(0)
        for events in bursts:
            self.assertEqual(list(first_frames(streams, read, 2)), events + [b"T"])

    def test_later_stripe_releases_stalled_frames(self):
        import struct
        import threading
        gate = threading.Event()
        events = [b"B" + bytes([i]) for i in range(4)]
        slow = iter([events[0], events[2], b"T"])
        def wrapped(i):
            previous = events[i-1]
            return b"R" + struct.pack("<I", len(previous)) + previous + events[i]
        fast = iter([b"F" + events[0], wrapped(1), wrapped(3), b"T"])
        def receive(stream):
            if stream is slow and not gate.wait(2):
                raise TimeoutError("Backup did not arrive")
            return next(stream)
        received = first_frames([slow, fast], receive, 2)
        try:
            self.assertEqual([next(received) for _ in events], events)
        finally:
            gate.set()
        self.assertEqual(list(received), [b"T"])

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
