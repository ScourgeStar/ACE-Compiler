"""Exercise the retained replay, including pre-admission and partial cancellations."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from economics import compare, evaluate, load_replay


REPORT = Path(__file__).resolve().parents[2]/"tests/framework/replay_gem5_result.json"
SLO = dict(ttft_ns=3_000_000, tpot_ns=400_000)
# Dimensionless test fixtures for arithmetic only.
PRICES = dict(cpu=10, dram_per_gib=2, pim_per_channel=3)
ENERGY = dict(cpu_w=2, dram_w_per_gib=3, pim_w_per_channel=1, dram_pj_per_byte=5,
              pim_burst_pj_per_byte=7, pim_dq_pj_per_byte=11, pim_pj_per_mac=13)


class EconomicsTests(unittest.TestCase):
    def setUp(self):
        self.report, _ = load_replay(REPORT)
        self.roi = dict(ticks=8_263_590_500, matrix_ops=184320,
                        traffic=[dict(dram_read_B=128, dram_write_B=64,
                                      system_read_B=1_000_000)]*4)

    def test_cancelled_and_one_token(self):
        r = evaluate(self.report, **SLO)
        self.assertEqual((r["total"], r["cancelled"], r["good_requests"], r["good_tokens"]),
                         (6, 3, 2, 3))
        self.assertAlmostEqual(r["goodput_rps_per_gib"], 1e9/8_263_417)
        self.assertAlmostEqual(r["goodput_tokens_per_s"], 3e9/8_263_417)
        self.assertIsNone(r["estimated_cost"])
        self.assertIsNone(r["estimated_energy_j"])
        single = evaluate(self.report, ttft_ns=862635, tpot_ns=0)
        self.assertEqual(single["good_tokens"], 1)
        self.assertEqual(evaluate(self.report, ttft_ns=862634, tpot_ns=0)["good_tokens"], 0)

    def test_mean_tpot_inclusive(self):
        # Request 7 has a 1,050,898 ns first gap, averaging 705,046 ns over both gaps.
        self.assertEqual(evaluate(self.report, ttft_ns=5261398, tpot_ns=705046)["good_tokens"], 6)
        self.assertEqual(evaluate(self.report, ttft_ns=5261398, tpot_ns=705045)["good_tokens"], 3)

    def test_capacity_cost_and_energy(self):
        r = evaluate(self.report, **SLO, roi=self.roi, pim_channels=2, prices=PRICES, energy=ENERGY)
        expected = 10*8_263_590_500/1e12 + (768*5+2_375_680*7+87_360*11+1_186_816*13)/1e12
        self.assertAlmostEqual(r["estimated_energy_j"]["total"], expected, places=13)
        self.assertAlmostEqual(r["estimated_energy_j"]["good_tokens_per_j"], 3/expected)
        self.assertEqual(r["estimated_cost"]["total"], 20)
        other = evaluate(self.report, **SLO, pim_channels=4, prices=PRICES)
        self.assertEqual(compare(r, other)["candidate_cost_headroom"], -6)
        self.assertTrue(compare(r, other)["equal_capacity_channels"])
        self.assertFalse(compare(r, other)["equal_installed_pim_channels"])
        self.report["memory"]["memory_gib"] = 4
        larger = evaluate(self.report, **SLO, pim_channels=2, prices=PRICES)
        self.assertFalse(compare(r, larger)["equal_capacity_channels"])
        self.assertEqual(larger["goodput_rps_per_gib"], r["goodput_rps_per_gib"]/2)

    def test_degenerate_and_mismatched_comparisons(self):
        empty = evaluate(self.report, ttft_ns=0, tpot_ns=0, pim_channels=2, roi=self.roi, energy=ENERGY)
        self.assertIsNone(empty["estimated_energy_j"]["j_per_good_request"])
        self.assertIsNone(compare(empty, empty)["break_even_cost_ratio"])
        for change in (dict(requests_sha256="different"), dict(ttft_ns=1)):
            with self.assertRaises(ValueError):
                compare(empty, dict(empty, **change))

    def test_invalid_inputs(self):
        for kw in (dict(prices=PRICES), dict(pim_channels=1), dict(pim_channels=5),
                   dict(pim_channels=2, energy=ENERGY), dict(roi=dict(self.roi, ticks=1)),
                   dict(pim_channels=2, prices={"cpu": 2}),
                   dict(pim_channels=2, prices=dict(PRICES, cpu=float("inf"))),
                   dict(pim_channels=2, energy=dict(ENERGY, cpu_w=-1), roi=self.roi)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                evaluate(self.report, **SLO, **kw)
        self.report["requests"][2]["token_ns"][0] = 8_000_000
        with self.assertRaises(ValueError):
            evaluate(self.report, **SLO)


if __name__ == "__main__":
    unittest.main()
