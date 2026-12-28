"""Analytical sanity cases for the post hoc FFN interval check. No timings."""
from copy import deepcopy
import json
import unittest

from diagnose import RESULTS, inspect, overlap_limits


class FFNTimeline(unittest.TestCase):
    def test_interval_encloses_every_legal_position(self):
        # FFN has a fixed duration and can start anywhere inside [10, 60].
        # Check full, partial, interior and disjoint Decode intervals.
        for start, end, duration in ((0, 90, 40), (15, 25, 25), (51, 71, 20), (70, 85, 30)):
            lo, hi = overlap_limits([[0, 5, 10, 60]], end*10**6, end-start, duration)
            for f in range(10, 61-duration):
                overlap = max(0, min(end, f+duration)-max(start, f))
                self.assertLessEqual(lo, overlap)
                self.assertGreaterEqual(hi, overlap)

    def test_accounting_accepts_consistent_service(self):
        # All 40 us overlap, so 50% loss requires 20 us of solo work.
        r = dict(mode="immediate", kernel="toy", prefill_end_us=60, decode_end_us=90,
                 roi_us=90, predicted_roi_us=90,
                 guest=dict(gate_enabled=0, gate_wait_us=0, dec_batches=1, d_thread=1,
                            ffn_us=40, p_count=1, padded_m=16, p_layers_us=[[0, 5, 10, 60]],
                            decode_us=90, joint=dict(decode_end_ticks=90_000_000)))
        for solo in (18, 20, 22):
            variant = dict(solo_ffn_us_per_layer=solo, ffn_service=dict(rows=16, lost_service=0.5))
            self.assertEqual(inspect(r, variant)["consistent_with_fixed_service"], solo == 20)

    def test_reject_incompatible_timelines(self):
        data = json.loads((RESULTS/"transfer.json").read_text())["measured"]["joint"]
        variant = json.loads((RESULTS/"explain.json").read_text())["variants"][data["kernel"]]
        for key, value in (("gate_enabled", 1), ("dec_batches", 2), ("d_thread", 0),
                           ("ffn_us", data["roi_us"])):
            r = deepcopy(data)
            r["guest"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                inspect(r, variant)


if __name__ == "__main__":
    unittest.main()
