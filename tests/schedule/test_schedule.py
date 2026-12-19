"""Run with python3 tests/schedule/test_schedule.py after building ace-opt.

Set ACE_OPT to exercise a different build. No inference weights are required.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from emit_plan import DEFAULT_OPT, ROOT, extract_plan


OPT = os.environ.get("ACE_OPT", str(DEFAULT_OPT))
REDUCED = ROOT / "experiments/exp3_compiler_ablation/exp3_ablation_kernels.mlir"


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def kernels(self, config):
        src = self.directory / "projections.mlir"
        subprocess.run([sys.executable, ROOT / "python/ace_compiler/emit_model_mlir.py",
                        "--config", ROOT / "models" / config, "--prefix", "model",
                        "--out-mlir", src, "--out-header", self.directory / "model.h"],
                       check=True, stdout=subprocess.DEVNULL)
        return src

    def plan(self, src, batch, seq, *extra):
        hdr = self.directory / "plan.h"
        optimized = self.directory / "optimized.mlir"
        data = subprocess.check_output([
            sys.executable, ROOT / "tests/schedule/emit_plan.py", "--mlir", src,
            "--ace-opt", OPT, "--batch", str(batch), "--seq-len", str(seq),
            "--header", hdr, "--opt-mlir", optimized, *extra], text=True)
        plan = json.loads(data)
        header = hdr.read_text()
        for key, value in plan.items():
            self.assertIn(f"#define ACE_PLAN_{key.upper()} {value}\n", header)
        for key, value in extract_plan(optimized.read_text()).items():
            self.assertEqual(plan[key], value)
        return plan

    def test_qwen_matrix_and_attention_counts(self):
        src = self.kernels("qwen2.5-7b.json")
        weights = 233_046_016
        for batch, masks in [(1, (15, 15)), (64, (3, 12)), (128, (1, 14))]:
            with self.subTest(batch=batch):
                p = self.plan(src, batch, 16384)
                self.assertEqual(p["prefill_flops_per_layer"], 2 * 64 * weights)
                self.assertEqual(p["decode_flops_per_layer"],
                                 2 * batch * weights + 4 * batch * 16384 * 28 * 128)
                self.assertEqual(p["decode_kv_bytes_per_layer"], 4 * batch * 16384 * 512)
                self.assertEqual((p["prefill_channel_mask"], p["pim_channel_mask"]), masks)
                self.assertLessEqual(p["est_makespan_ns"], p["est_serial_ns"])
        forced = self.plan(src, 1, 16384, "--force-cross")
        self.assertEqual(forced["pipeline_mode"], 1)
        self.assertEqual(forced["prefill_channel_mask"], 3)
        self.assertEqual(forced["pim_channel_mask"], 12)
        self.assertGreater(forced["est_makespan_ns"], forced["est_serial_ns"])

    def test_tiny_plan_and_llvm_callbacks(self):
        src = self.kernels("qwen2.5-tiny-verify.json")
        plan = self.plan(src, 1, 70, "--layers", "2")
        self.assertEqual(plan["prefill_flops_per_layer"], 18_874_368)
        self.assertEqual(plan["decode_flops_per_layer"], 330_752)
        self.assertEqual(plan["decode_kv_bytes_per_layer"], 17_920)
        self.assertEqual(plan["pipeline_mode"], 1)
        self.assertEqual(plan["epoch_staged_kv"], 1)
        llvm = subprocess.check_output([OPT, self.directory / "optimized.mlir",
                                        "--convert-ace-to-llvm"], text=True)
        self.assertEqual(llvm.count("llvm.call @ace_runtime_apply_schedule_plan"), 7)
        extra = self.plan(src, 1, 70, "--layers", "2", "--host-extra-ns", "1000")
        self.assertEqual(extra["est_ace_ns"], plan["est_ace_ns"] + 2000)
        self.assertEqual(extra["est_pim_ns"], plan["est_pim_ns"])

    def test_reduced_exp3_and_malformed_input(self):
        result = subprocess.check_output([
            OPT, REDUCED, "--ace-ddr-pim-partition=layer-prefill-n=1536 "
            "ddr-channels=4 decode-batch=1 decode-seq-len=1024 num-layers=2",
            "--ace-emit-access-profile=emit-schedule-plan=true"], text=True)
        self.assertEqual(result.count('"ace.schedule_plan"'), 4)
        self.assertEqual(result.count("est_ace_ns = 3627770 : i64"), 4)
        self.assertEqual(result.count("est_pim_ns = 238043 : i64"), 4)
        self.assertNotIn("ace.prefill_flops_per_layer", result)
        rejected = subprocess.run([OPT, REDUCED, "--ace-ddr-pim-partition=full-layer=true"],
                                  text=True, capture_output=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("full-layer requires seven", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
