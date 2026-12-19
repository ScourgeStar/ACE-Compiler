"""Cross-check persistent copies, group boundaries, and lowered commands."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import OPT, fit_replicas, prepare_batch, read
from ace_compiler.pipeline import _emit, _parse_plan, compile_kernels
from ace_compiler.placement import plan_placement
from ace_compiler.weights import normalize_config

CFG = normalize_config(read(ROOT/"models/qwen2.5-7b.json"))
TINY = normalize_config(read(ROOT/"models/qwen-tiny-cross.json"))


class AllocationTests(unittest.TestCase):
    def test_cpu_only_budget_counts_the_cacheable_arena(self):
        rows = [dict(prompt=range(2048), max_new_tokens=1)]*5
        def plan(mode):
            return prepare_batch(CFG, rows, 5, False, 2, 32, placement=plan_placement(CFG, mode))
        cpu, shared = plan("cpu"), plan("shared")
        self.assertEqual(cpu["host_estimate_bytes"], shared["host_estimate_bytes"]+cpu["window_bytes"])
        self.assertIsNone(cpu["window_base"])

    def test_groups_and_bounds(self):
        rows = [dict(prompt=range(16384), max_new_tokens=1)]*20
        for mode, bound in (("full", 4), ("shared", 19), ("staggered", 15), ("grouped", 15)):
            p = plan_placement(CFG, mode)
            layout = prepare_batch(CFG, rows, bound, False, 2, 32, placement=p)
            self.assertEqual(layout["prefix_bytes"], 896 << 20)
            self.assertEqual(layout["kv_bytes"], bound * layout["prefix_bytes"])
            self.assertLessEqual(layout["host_estimate_bytes"], layout["window_base"])
            self.assertLessEqual(layout["window_base"]+layout["window_bytes"], 32 << 30)
            if mode in ("staggered", "grouped"):
                self.assertEqual(layout["window_base"]+layout["split_bytes"], 16 << 30)
            with self.assertRaisesRegex(ValueError, "budget"):
                prepare_batch(CFG, rows, bound+1, False, 2, 32, placement=p)

    def test_above_32g_window(self):
        rows = [dict(prompt=range(16384), max_new_tokens=1)]*50
        layout = prepare_batch(CFG, rows, 50, False, 2, 64, placement=plan_placement(CFG, "staggered"))
        self.assertGreater(layout["window_bytes"], 32 << 30)
        self.assertLessEqual(layout["window_base"] + layout["window_bytes"], 64 << 30)
        with self.assertRaisesRegex(ValueError, "window"):
            prepare_batch(CFG, rows, 50, False, 2, 64)
        with self.assertRaisesRegex(ValueError, "ABI"):
            prepare_batch(CFG, rows, 2, False, abi=1, placement=plan_placement(CFG, "shared"))

    def test_automatic_budget(self):
        rows = [dict(prompt=range(16384), max_new_tokens=1)]*8
        fitted = fit_replicas(CFG, rows, 8, False, 2, 32)
        self.assertGreater(fitted["replica_bytes"], 0)
        self.assertLess(fitted["replica_bytes"], fitted["projection_bytes"])
        self.assertLessEqual(fitted["replica_bytes"], fitted["replica_budget_bytes"])
        self.assertLess(fitted["unallocated_host_bytes"], min(plan_placement(CFG, "full")["matrix_bytes"]))
        with self.assertRaisesRegex(ValueError, "budget"):
            fit_replicas(CFG, rows*3, 24, False, 2, 32)


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "needs ACE toolchain")
class CompilerTests(unittest.TestCase):
    def test_large_plan_and_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p = plan_placement(CFG, "selective", 3262644224)
            plan = compile_kernels(CFG, out, OPT, p)
            self.assertEqual(plan["layer_channels"], [3,12]*14)
            self.assertEqual(plan["layer_skew"], 1)
            self.assertEqual(sum(op == 4 for op, *_ in plan["decode_program"]), 7)
            text = (out/"opt.mlir").read_text()
            with self.assertRaisesRegex(ValueError, "metadata"):
                _parse_plan(CFG, text.replace("ace.layer_skew = 1", "ace.layer_skew = 0"), p)

    def test_bad_mask_rejected_before_lowering(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p = plan_placement(TINY, "staggered")
            for masks in ([0], [128, 0], [1, 0]):
                _emit(TINY, out, dict(p, masks=masks))
                r = subprocess.run([OPT, out/"model.mlir",
                    "--ace-ddr-pim-partition=addressed-head-dim=32 full-layer=true pipeline-mode=1 "
                    "adaptive-channel-split=false epoch-staged-kv=true decode-batch=1 "
                    "num-layers=2 ddr-channels=4"], text=True, capture_output=True)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("replica mask", r.stderr)


if __name__ == "__main__":
    unittest.main()
