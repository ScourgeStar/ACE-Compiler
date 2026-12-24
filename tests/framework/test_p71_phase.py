"""Check AW-PIM admission, command accounting and causal graph reconstruction."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.dispatch import DispatchAudit, phase_args, phase_eligible, set_phase_policy
from ace_compiler.framework import build, read, run, write
from ace_compiler.graph import execution_from_result
from ace_compiler.replay import replay
from ace_compiler.service import Session

PLAN = dict(layers=2, layer_channels=[15, 15], placement=dict(policy="shared", masks=[0, 0]),
            dispatch_version=1, pim_phase_version=1, decode_micro_batch=2)
LAYOUT = dict(decode_thread=True, placement="shared", fast_runtime=True, tensor_parallel=4)


class PhaseTests(unittest.TestCase):
    def test_threshold_uses_actual_micro_batches(self):
        for pos, lanes, answer in ((127, 1, False), (128, 0, False), (128, 4, True),
                                   (128, 5, False), (447, 6, False), (448, 6, True)):
            self.assertEqual(phase_eligible(PLAN, pos, lanes), answer)
        self.assertTrue(phase_eligible({}, 128, 8))  # one unsplit group

    def test_controls_and_incompatible_launches(self):
        layout = dict(LAYOUT)
        set_phase_policy(layout, {}, "cross", None)
        self.assertEqual(phase_args(layout, "cross"), [])
        set_phase_policy(layout, PLAN, "cross", True)
        self.assertEqual(phase_args(layout, "cross"), ["--pim-phase-aware"])
        self.assertEqual(phase_args(layout, "serial"), ["--pim-phase-basic"])
        self.assertEqual(len(phase_args(layout, "serial")[0]), len(phase_args(layout, "cross")[0]))
        for change in [dict(decode_thread=False), dict(tensor_parallel=1),
                       dict(fast_runtime=False), dict(placement="cpu")]:
            with self.assertRaises(ValueError):
                set_phase_policy(dict(LAYOUT, **change), PLAN, "cross", True)
        for plan, mode, flag in [({}, "cross", True), (PLAN, "serial", True), (PLAN, "cross", 1),
                                 (dict(PLAN, deployment={}), "cross", True)]:
            with self.assertRaises(ValueError):
                set_phase_policy(dict(LAYOUT), plan, mode, flag)

    def test_wrong_window_is_detected_even_when_count_is_correct(self):
        def make(order):
            audit = DispatchAudit(PLAN, dict(LAYOUT, pim_phase_aware=True))
            for i, pos in enumerate(order):
                audit.paired_epoch(i, 0, 2, pos=pos, count=1)
            return audit
        current = make([64, 128])
        stats = dict(dispatch_checksum=current.checksum, dispatch_windows=2,
                     pim_gate_windows=1, pim_gate_wait_ticks=0)
        current.check(stats)
        with self.assertRaisesRegex(ValueError, "checksum"):
            make([128, 64]).check(stats)
        for patch in (dict(pim_gate_windows=0), dict(pim_gate_windows=True),
                      dict(pim_gate_wait_ticks=-1), dict(pim_gate_wait_ticks=None)):
            with self.assertRaises(ValueError):
                current.check(dict(stats, **patch))
        with self.assertRaisesRegex(ValueError, "wait"):
            make([0, 64]).check(dict(stats, pim_gate_windows=0, pim_gate_wait_ticks=1))


@unittest.skipUnless(os.getenv("ACE_TEST_P71") == "1", "requires ace-opt and SDE")
class PhaseIntegration(unittest.TestCase):
    def test_real_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = read(ROOT/"experiments/placement/p6_grid_config.json")
            write(p/"cfg", dict(cfg, max_position_embeddings=512))
            bundle = p/"bundle"
            build(p/"cfg", None, bundle, fast_runtime=True, placement="shared", tail_tiles=True,
                  tensor_parallel=4, ffn_tensor_parallel=8, pim_lm_head=True, decode_micro_batch=1)
            rows = [dict(id=10, prompt=[1, 2], max_new_tokens=4),
                    dict(id=20, prompt=[i % 64 for i in range(145)], max_new_tokens=1)]
            write(p/"batch", rows)
            write(p/"trace", [dict(r, arrival_ns=0) for r in rows])
            opts = dict(decode_thread=True, prefill_threads=8, engine="sde", pim_phase_aware=True)
            replay(bundle, p/"trace", p/"timed", **opts)
            with Session(bundle, p/"live", **opts) as session:
                session.submit(rows)
                session.drain()
                session.run()
            measured = dict(opts)
            if os.getenv("ACE_TEST_P71_O3") == "1":
                measured.update(engine="gem5", num_cores=9, pim_detail=True, private_l2=True,
                                pim_quantum_divisor=8, pim_cacheable_io=True, stable_argv=True)
            a = run(bundle, p/"batch", p/"aware", verify=True, **measured)
            b = run(bundle, p/"batch", p/"basic", verify=True, **dict(measured, pim_phase_aware=False))
            self.assertEqual(a["output_sha256"], b["output_sha256"])
            self.assertEqual(a["execution"]["commands"], b["execution"]["commands"])
            self.assertEqual(a["execution"]["commands"], 95)
            self.assertEqual(b["execution"]["pim_gate_windows"], 0)
            for arm in ("aware", "timed", "live"):
                f = p/arm/"result.json"
                out = read(f)
                self.assertEqual(out["execution"]["pim_gate_windows"], 1)
                self.assertEqual([r["token_ids"] for r in out["requests"]],
                                 [r["token_ids"] for r in a["requests"]])
                epochs = execution_from_result(bundle, f)["epochs"]
                self.assertEqual([w["pim_gate"] for e in epochs for w in e.get("dispatch_windows", [])],
                                 [False, False, True])
                self.assertTrue(all(e["prefill"] not in e["decodes"] for e in epochs))
            if measured["engine"] == "gem5":
                self.assertGreater(a["execution"]["pim_gate_wait_ticks"], 0)
                for key in ("matrix_ops", "pim_macs"):
                    self.assertEqual(a["device"][key], b["device"][key])
                self.assertEqual(a["device"]["matrix_ops"], 112640)
                self.assertEqual(a["device"]["pim_macs"], 1030144)
                args = [read(p/x/"gem5-cross/gem5/summary.json")["guest_args"] for x in ("aware", "basic")]
                self.assertIn("--pim-phase-aware", args[0])
                self.assertEqual([arg.replace("--pim-phase-aware", "--pim-phase-basic") for arg in args[0]],
                                 args[1])
                for r in (a, b):
                    self.assertTrue(all(c["RefreshDeadlineMisses"] == 0 for c in r["device"]["channels"]))
                    print("PIM phase", r["memory"]["pim_phase_aware"],
                          "wait ticks", r["execution"]["pim_gate_wait_ticks"],
                          "ROI ticks", r["device"]["roi_end_tick"] - r["device"]["roi_begin_tick"],
                          "output", r["output_sha256"])

            # Three independent micro-batches require pos >= 448, even on
            # partial layer slices. Two slices at that position must be gated.
            many = [dict(id=i, prompt=[i], max_new_tokens=22) for i in (1, 2, 3)]
            many.append(dict(id=4, prompt=[2]*449, max_new_tokens=1))
            write(p/"many", many)
            report = run(bundle, p/"many", p/"sliced", verify=True, decode_batch=3,
                         slots=4, prefill_slice_layers=1, **opts)
            self.assertEqual(report["execution"]["pim_gate_windows"], 2)


if __name__ == "__main__":
    unittest.main()
