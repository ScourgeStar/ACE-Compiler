"""Cross-check dedicated launch barriers, masks and active Decode suffixes."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.dispatch import DispatchAudit, has_pool_partner, pool_windows, weight_mask
from ace_compiler.framework import build, read, run, serial_epoch, write
from ace_compiler.graph import execution_from_result
from ace_compiler.replay import replay
from ace_compiler.service import Session


def colored(layers=8, group=4, masks=None):
    return dict(dispatch_version=1, layers=layers, layer_skew=min(group, layers-1),
                layer_channels=[12 if i//group % 2 else 3 for i in range(layers)],
                placement=dict(policy="selective", masks=masks or [0]*layers))


class DispatchTests(unittest.TestCase):
    def test_tail_is_eligible_only_for_pool_dispatch(self):
        plan = colored()
        self.assertEqual(list(pool_windows(plan, 2, 4)), [(0, 0, 0, 4), (2, 4, 4, 8)])
        self.assertEqual(list(pool_windows(plan, 6, 8)), [(6, 8, 0, 4), (0, 0, 4, 8)])
        self.assertFalse(serial_epoch(plan, 0, 6, 64, [2], 16, decode_thread=True, end=8))
        self.assertTrue(serial_epoch(plan, 0, 6, 64, [2], 16, end=8))
        self.assertTrue(serial_epoch(plan, 1, 6, 64, [2], 16, decode_thread=True, end=8))
        del plan["dispatch_version"]
        self.assertTrue(serial_epoch(plan, 0, 6, 64, [2], 16, decode_thread=True, end=8))

    def test_sparse_and_complete_replication(self):
        plan = colored(masks=[0, 0, 0, 0, 1, 127, 0, 0])
        self.assertEqual([weight_mask(plan, i) for i in (4, 5, 6)], [15, 3, 12])
        self.assertTrue(serial_epoch(plan, 0, 4, 64, [2], 16, decode_thread=True, end=5))
        self.assertEqual(list(pool_windows(plan, 4, 6)),
                         [(4, 5, 0, 0), (0, 0, 0, 4), (5, 6, 4, 8)])
        self.assertFalse(has_pool_partner(colored(8, 8), 0, 8))

    def test_disjoint_order_and_full_coverage(self):
        for layers in (3, 8, 11, 28):
            for group in (1, 2, 4, layers//2, layers):
                for masks in (None, ([0, 17, 127, 0, 64] * 6)[:layers]):
                    plan = colored(layers, group, masks)
                    for width in (1, 2, 3, 4, 7, layers):
                        for begin in range(0, layers, width):
                            end = min(layers, begin+width)
                            ps, ds, paired = [], [], False
                            for p, pe, d, de in pool_windows(plan, begin, end):
                                self.assertTrue(p < pe or d < de)
                                ps.extend(range(p, pe))
                                ds.extend(range(d, de))
                                paired |= p < pe and d < de
                                for i in range(p, pe):
                                    for j in range(d, de):
                                        self.assertFalse(weight_mask(plan, i) & plan["layer_channels"][j])
                            self.assertEqual(ps, list(range(begin, end)))
                            self.assertEqual(ds, list(range(layers)))
                            self.assertEqual(paired, has_pool_partner(plan, begin, end))

    def test_checksum_rejects_changed_boundaries_or_replication(self):
        layout = dict(decode_thread=True)
        expected = DispatchAudit(colored(), layout)
        expected.paired_epoch(1, 2, 4)
        stats = dict(dispatch_checksum=expected.checksum, dispatch_windows=expected.count)
        expected.check(stats)
        for key in stats:
            with self.assertRaisesRegex(ValueError, key):
                expected.check(dict(stats, **{key: stats[key] + 1}))
        for plan, ordinal, begin in ((colored(), 1, 1), (colored(), 2, 2),
                                     (colored(masks=[0, 0, 1, 0, 0, 0, 0, 0]), 1, 2)):
            other = DispatchAudit(plan, layout)
            other.paired_epoch(ordinal, begin, 4)
            with self.assertRaisesRegex(ValueError, "dispatch_checksum"):
                other.check(stats)


@unittest.skipUnless(os.environ.get("ACE_TEST_FRAMEWORK") == "1", "requires ACE toolchain")
class WorkerDispatchTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ACE_TEST_DISPATCH_GEM5") == "1", "opt-in selective O3")
    def test_selective_odd_slice_sde_and_o3(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = read(ROOT / "models/qwen-tiny-cross.json")
            cfg["num_hidden_layers"] = 4
            write(out / "config.json", cfg)
            rows = [dict(id=1, prompt=[1, 2], max_new_tokens=3),
                    dict(id=2, prompt=list(range(16)), max_new_tokens=1)]
            write(out / "input.json", rows)
            scores = [[0]*7 for _ in range(4)]
            scores[2][0] = 1
            bundle = out / "model"
            build(out / "config.json", None, bundle, placement="selective", group_size=2,
                  layer_skew=2, replica_budget_bytes=2*cfg["hidden_size"]**2,
                  benefits=scores, fast_runtime=True, tail_tiles=True)
            report = run(bundle, out / "input.json", out / "o3", engine="gem5",
                         prefill_slice_layers=3, num_cores=2, private_l2=True,
                         decode_thread=True, pim_detail=True, pim_cacheable_io=True,
                         pim_quantum_divisor=8, verify=True)
            self.assertTrue(report["verified"])
            self.assertEqual(report["execution"]["paired_steps"], 2)
            self.assertEqual(report["execution"]["dispatch_windows"], 5)
            dag = execution_from_result(bundle, out / "o3/result.json")
            windows = [w for e in dag["epochs"] for w in e.get("dispatch_windows", [])]
            self.assertEqual([w["prefill_masks"] for w in windows], [[], [3, 3], [15], [12], []])
            self.assertEqual([w["pim_masks"] for w in windows], [[3, 3], [12, 12], [], [3, 3], [12, 12]])

    def test_dedicated_run_replay_and_live_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = read(ROOT / "models/qwen-tiny-cross.json")
            cfg["num_hidden_layers"] = 4
            write(out / "config.json", cfg)
            rows = [dict(id=1, prompt=[1, 2], max_new_tokens=7),
                    dict(id=2, prompt=[3, 4, 5], max_new_tokens=2)]
            write(out / "input.json", rows)
            write(out / "trace.json", [dict(r, arrival_ns=0) for r in rows])
            # Replicate only Q of L2. That layer reads both pools while L3
            # remains eligible despite its position after the old skew cutoff.
            scores = [[0]*7 for _ in range(4)]
            scores[2][0] = 1
            bundle = out / "model"
            build(out / "config.json", None, bundle, placement="selective", group_size=2,
                  layer_skew=2, replica_budget_bytes=2*cfg["hidden_size"]**2,
                  benefits=scores, fast_runtime=True, tail_tiles=True)
            opts = dict(engine="host", slots=2, prefill_slice_layers=1, decode_thread=True)
            base = run(bundle, out / "input.json", out / "serial", policy="serial", **opts)
            a = run(bundle, out / "input.json", out / "run", **opts)
            b = replay(bundle, out / "trace.json", out / "trace", **opts)
            with Session(bundle, out / "live", **opts) as session:
                session.submit(rows)
                session.drain()
                c = session.run()
            self.assertEqual(base["execution"]["dispatch_windows"], 0)
            for rep, folder in ((a, "run"), (b, "trace"), (c, "live")):
                self.assertEqual([r["token_ids"] for r in rep["requests"]],
                                 [r["token_ids"] for r in base["requests"]])
                self.assertEqual(rep["execution"]["paired_steps"], 3)
                self.assertEqual(rep["execution"]["dispatch_windows"], 6)
                dag = execution_from_result(bundle, out / folder / "result.json")
                self.assertNotIn("dispatch_windows", dag["epochs"][6])
                last = dag["epochs"][7]
                self.assertTrue(last["dispatch_verified"])
                self.assertEqual(last["dispatch_windows"][0],
                                 dict(prefill=[3, 4], decode=[0, 2], prefill_masks=[12], pim_masks=[3, 3]))
            a["execution"]["dispatch_checksum"] ^= 1
            write(out / "run/result.json", a)
            with self.assertRaisesRegex(ValueError, "dispatch_checksum"):
                execution_from_result(bundle, out / "run/result.json")


if __name__ == "__main__":
    unittest.main()
