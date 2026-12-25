"""Test all threshold outcomes without using model output as an observation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/placement"))
from p83_score_pair import WORK, decide


def arm(us, **changes):
    a = dict.fromkeys(WORK, 1)
    a.update(case="moderate", arm="aware", gate_enabled=1, refresh_deadline_misses=0,
             dram_read_bytes=[100]*4, dram_write_bytes=[20]*4, roi_us=us, prefill_us=1,
             decode_us=1, gate_wait_us=1, row_conf=1, receipt_sha256="synthetic")
    return dict(a, **changes)


class PairTest(unittest.TestCase):
    def test_threshold(self):
        a, b = arm(106000), arm(106001)
        for x,y,wanted in ((a,b,"only_B"),(b,a,"only_C"),(a,a,"both"),(b,b,"neither")):
            self.assertEqual(decide(x,y)["within_budget"], wanted)

    def test_unequal_or_invalid(self):
        for change in (dict(commands=2),dict(gate_enabled=0),dict(dram_read_bytes=[10]),
                       dict(case="long"),dict(refresh_deadline_misses=1)):
            with self.assertRaises(ValueError):
                decide(arm(106000),arm(103000,**change))


if __name__ == "__main__":
    unittest.main()
