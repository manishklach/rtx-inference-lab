import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from experiments.v11.suffix_verify import SuffixVerifier


class SuffixVerifierTests(unittest.TestCase):
    def verifier(self, predictions):
        verifier = SuffixVerifier.__new__(SuffixVerifier)
        verifier.width, verifier.suffix, verifier.start = 4, 2, 0
        verifier.graph = Mock()
        verifier.data = Mock()
        verifier.output = Mock()
        verifier.output.tolist.return_value = predictions
        row = SimpleNamespace(slot=0, req=SimpleNamespace(max_tokens=100),
                              emitted=7, length=15, token=2)
        verifier.engine = SimpleNamespace(eos={99}, live=[row], free=[], context=128)
        verifier.begin()
        return verifier, row

    def test_rejected_draft_advances_only_committed_positions(self):
        verifier, row = self.verifier([3, 90, 91, 92])
        result = verifier.advance([1, 2, 3, 4, 5, 1, 2])
        self.assertEqual(result, [3, 90])
        self.assertEqual((row.length, row.emitted, row.token), (17, 9, 90))
        self.assertEqual(verifier.engine.free, [])

    def test_eos_releases_slot_once(self):
        verifier, row = self.verifier([3, 99, 0, 0])
        self.assertEqual(verifier.advance([1, 2, 3, 4, 5, 1, 2]), [3, 99])
        self.assertEqual(verifier.engine.free, [0])
        self.assertFalse(verifier.engine.live)

    def test_falls_back_without_a_previous_suffix_or_space(self):
        verifier, row = self.verifier([])
        self.assertEqual(verifier.advance([1, 2, 3]), [])
        row.length = verifier.engine.context - 1
        self.assertEqual(verifier.advance([1, 2, 3, 4, 5, 1, 2]), [])
        verifier.graph.replay.assert_not_called()
