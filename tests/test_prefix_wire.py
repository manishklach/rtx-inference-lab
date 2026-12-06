import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments/v03"))
from burst_policy import PrefixWire
from rtx_benchmark import Request, shared_prefix_dataset

class PrefixWireTest(unittest.TestCase):
    def test_seed_reference_fallback_and_lane_isolation(self):
        rows = shared_prefix_dataset(100,384,128,128,0.8,0)
        for lane in range(4):
            enc, dec = PrefixWire(), PrefixWire()
            for start in range(4*lane,100,16):
                group=rows[start:start+4]
                packet=enc.pack(group)
                self.assertEqual(packet[0]==0, start!=4*lane)
                self.assertEqual(group,dec.unpack(packet,Request))
            for ids in ([17], [7]*384, [9]*400, rows[0].prompt_ids):
                group=[Request(101,list(ids),3)]
                self.assertEqual(group,dec.unpack(enc.pack(group),Request))
        with self.assertRaises(ValueError):
            PrefixWire().unpack(packet,Request)

if __name__=="__main__":
    unittest.main()
