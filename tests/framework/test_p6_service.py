"""Regression tests for P6 service accounting and the actual replay controller."""
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path.insert(0, str(HERE))
import p6_adaptive_tuning as tuning
import p6_qwen7b_service_eval as service


class CadenceTests(unittest.TestCase):
    def test_ttft_release_never_overrides_tpot_emergency(self):
        c = tuning.Cadence()
        c.observe(100, 10, 0)
        c.observe(20, 0, 1)
        width = lambda age, wait: c.width(28, 2, 14, 1, age, wait, 100, 1000)
        self.assertEqual(width(0, 699), 7)
        self.assertEqual(width(0, 700), 8)
        self.assertEqual(width(50, 800), 2)
        self.assertEqual(width(99, 800), 2)
        self.assertEqual(c.width(28, 2, 7, 0, 0, 0, 100, 0), 28)

    @unittest.skipUnless(shutil.which("gcc"), "C reference check requires gcc")
    def test_production_controller_step_by_step(self):
        """Compare selected K and both evolving EMA registers at every boundary."""
        rng = random.Random(72)
        c = tuning.Cadence()
        rows, expected = [], []
        for i in range(1000):
            tpot = rng.choice([1, 400000000, 500000000, (1 << 64) - 1])
            ttft = rng.choice([0, 1000000000, (1 << 64) - 1])
            age = rng.choice([0, tpot//2-1, tpot//2, rng.randrange(tpot)])
            wait = rng.choice([0, 7*ttft//10, 7*ttft//10+1])
            ndec = rng.randrange(5)
            coarse = rng.choice([0, 2, 4, 7, 14, 29])
            duration = rng.randrange(1, 1 << (64 if i % 50 == 0 else 28))
            width = c.width(28, 2, coarse, ndec, max(age, 0), wait, tpot, ttft)
            layers = 0 if ndec and i % 3 == 0 else min(width, rng.randint(1, 28))
            c.observe(duration, layers, ndec)
            rows.append(f"{coarse} {ndec} {max(age, 0)} {wait} {tpot} {ttft} {duration} {layers}")
            expected.append(f"{width} {c.pre_1l_ns} {c.dec_ns}")
        source = r"""
#include <inttypes.h>
#include <stdio.h>
#include "cadence.h"
int main(void) {
    ace_cadence_t s = {0};
    uint32_t coarse, d, layers;
    uint64_t age, wait, tpot, ttft, duration;
    while (scanf("%" SCNu32 " %" SCNu32 " %" SCNu64 " %" SCNu64 " %" SCNu64
                 " %" SCNu64 " %" SCNu64 " %" SCNu32, &coarse, &d, &age, &wait,
                 &tpot, &ttft, &duration, &layers) == 8) {
        uint32_t width = ace_cadence_width(&s, 28, 2, coarse, d, age, wait, tpot, ttft);
        ace_cadence_observe(&s, duration, layers, d);
        printf("%" PRIu32 " %" PRIu64 " %" PRIu64 "\n", width, s.pre_1l_ns, s.dec_ns);
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "controller"
            subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Werror",
                            "-I", ROOT / "tools/ace-run", "-x", "c", "-", "-o", binary],
                           text=True, input=source, check=True)
            result = subprocess.run([binary], text=True, input="\n".join(rows),
                                    stdout=subprocess.PIPE, check=True)
        self.assertEqual(result.stdout.splitlines(), expected)


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.systems, cls.meta = service.build_p6_systems()
        cls.hybrid = cls.systems["p6_hyb8p_k4_crs"]

    def test_head_charged_once_per_token_after_final_chunk(self):
        rows = [(0, 65, 3)]
        for dyn in (False, True):
            events = []
            a = tuning.simulate_service(rows, self.hybrid, slots=3, dynamic=dyn, events=events)
            head = self.hybrid["head_cost"]
            slower = {b: (ns + 10**6, host, pim) for b, (ns, host, pim) in head.items()}
            b = tuning.simulate_service(rows, dict(self.hybrid, head_cost=slower),
                                        slots=3, dynamic=dyn)
            self.assertEqual(sum(e["first"] for e in events), 1)
            self.assertEqual(a["head_ns"], 3*head[1][0])
            self.assertAlmostEqual(b["ttft_p99_ms"] - a["ttft_p99_ms"], 1)
            self.assertAlmostEqual(b["tpot_p99_ms"] - a["tpot_p99_ms"], 1)
            self.assertAlmostEqual(b["elapsed_s"] - a["elapsed_s"], 0.003)
            self.assertGreater(a["dynamic_j"], 0)

    def test_joint_epoch_charges_both_heads_and_never_reuses_a_decoder(self):
        events = []
        rows = [(0, 64, 6)] * 5
        r = tuning.simulate_service(rows, dict(self.hybrid, slice_k=0), slots=5, events=events)
        self.assertTrue(any(e["first"] and len(e["decode"]) == 4 for e in events))
        self.assertTrue(all(len(e["decode"]) == len(set(e["decode"])) for e in events))
        heads = self.hybrid["head_cost"]
        self.assertEqual(r["head_ns"], 5 * heads[1][0] +
                         sum(heads[len(e["decode"])][0] for e in events if e["decode"]))
        self.assertEqual(r["output_tokens"], 30)

    def test_fixed_dynamic_identical_at_equal_width(self):
        rows = [(0, 64, 5)] * 5
        s = dict(self.hybrid, slice_k=28)
        a = tuning.simulate_service(rows, s, slots=5)
        b = tuning.simulate_dynamic_cadence(rows, s, slots=5, k_fine=28, k_coarse=28)
        self.assertEqual(a, b)
        self.assertGreater(a["paired_batches"], 0)

    def test_unaligned_dynamic_windows_on_historical_grid(self):
        s = self.systems["p4_opt_1x4_k4_crs"]
        r = tuning.simulate_dynamic_cadence([(0, 64, 4)] * 3, s, slots=3, k_fine=7, k_coarse=7)
        self.assertEqual(r["output_tokens"], 12)
        self.assertIn(7, r["k_hist"])
        self.assertEqual(r["coverage"]["historical"], r["paired_batches"])

    def test_overhead_and_coverage(self):
        rows = [(0, 64, 2)]
        a = tuning.simulate_service(rows, self.hybrid, slots=1)
        b = tuning.simulate_service(rows, self.hybrid, slots=1, slice_overhead_ns=0)
        self.assertEqual(a["slice_overhead_ns"], 7*tuning.SLICE_OVERHEAD_NS)
        self.assertAlmostEqual(a["ttft_p99_ms"] - b["ttft_p99_ms"], 1.4)
        drb = tuning.Projection(self.systems["p6_hyb8p_drb_k4_crs"])
        single = tuning.Projection(self.hybrid)
        strict = tuning.Projection(self.systems["p6_hyb8p_exact_k4_crs"])
        self.assertGreater(strict.credit(0, 4, 100, 100, 64, 0, 1, 129)[1], 0)
        self.assertEqual(strict.credit(0, 4, 100, 100, 64, 0, 1, 130)[1], 0)
        self.assertEqual(strict.credit(0, 4, 100, 100, 64, 64, 1, 129)[1], 0)
        for batch in range(1, 5):
            for m, pos, kv in ((64, 0, 128), (64, 512, 1024), (64, 0, 4095), (16, 0, 128)):
                case = (0, 4, 100, 100, m, pos, batch, (kv+1)*batch)
                if (batch, m, pos, kv) == (4, 64, 0, 128):
                    self.assertEqual(drb.credit(*case)[0], "dual")
                    self.assertEqual(single.credit(*case), ("unmeasured", 0))
                else:
                    self.assertEqual(drb.credit(*case), single.credit(*case))

    def test_hybrid_reads_and_decode_monotonicity(self):
        model = tuning.Projection(self.hybrid)
        v2 = service.index(service.read(HERE / "p6_7b_p0_contention_v2.json"))
        self.assertEqual(model.prefill(64, 0), service.p4._cost(v2["pre_v2_hyb8p_m64_pos0"])[:2])
        self.assertLess(model.prefill(32, 0)[1], 2 * model.projection_gb)
        grid = [[model.decode(b, b*(kv+1))[0] for b in (1, 2, 3, 4)]
                for kv in (16, 128, 512, 1024, 2048, 3072, 4095)]
        self.assertTrue(all(sorted(row) == list(row) for row in (*grid, *zip(*grid))))

    def test_interpolate_only_missing_head_batches(self):
        rows = [r for r in service.read(HERE / "p6_7b_lmhead.json")
                if r["mode"] == "cpu_1c" or r["mode"] == "pim_4ch" and r["batch"] in (1, 4)]
        b1 = next(r for r in rows if r["mode"] == "pim_4ch" and r["batch"] == 1)
        costs = tuning.head_costs(rows + [dict(b1, batch=2, roi_ms=4.0)])["pim_4ch"]
        self.assertEqual(costs[2][0], 4000000)
        self.assertEqual(costs[3][0], round((costs[2][0] + costs[4][0])/2))
        with self.assertRaisesRegex(ValueError, "reversed"):
            tuning.head_costs(rows + [dict(b1, batch=2, roi_ms=0.01)])

    def test_reject_stale_inputs_and_handle_oom(self):
        self.assertTrue(tuning.simulate_service([(0, 64, 1)], self.hybrid, slots=0)["oom"])
        for trace in ([], [(1, 2, 3), (0, 3, 4)], [(0, 4096, 2)]):
            with self.assertRaises(ValueError):
                tuning.simulate_service(trace, self.hybrid, slots=4)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tuning.head_costs([r for r in service.read(HERE / "p6_7b_lmhead.json") if r["batch"] != 4])
        row = service.read(HERE / "p6_7b_p2_7b_anchors.json")[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            service.index([row, row])
        with self.assertRaisesRegex(ValueError, "single-batch"):
            service.cost({row["tag"]: dict(row, dec_batches=4)}, row["tag"], "decode", b=row["b"])


if __name__ == "__main__":
    unittest.main()
