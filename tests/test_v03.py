import unittest
from collections import namedtuple

from experiments.v03.burst_policy import pack18, unpack18, encode_events, decode_events

Request = namedtuple("Request", "req_id prompt_ids max_tokens")
Event = namedtuple("Event", "req_id token_id finished")


class BurstFrames(unittest.TestCase):
    def test_request_roundtrip(self):
        for tail in range(1, 5):
            rows = [Request(99, [0, 65535, 65536, 131072, 262143], 10),
                    Request(0, [150000] * tail, 1)]
            packet = pack18(rows)
            self.assertEqual(unpack18(packet, Request), rows)
            with self.assertRaises(ValueError):
                unpack18(packet[:-1], Request)

    def test_event_roundtrip(self):
        events = [Event(99, 151643, True), Event(0, 0, False)]
        self.assertEqual(list(decode_events(encode_events(events)[1:])), events)
