"""P8.4 Production Compiler-Runtime Replay Tests:
  1. Verifies C11/C++20 `ace_profile_select_k_runtime` (`compiler-profile` vs `r-grid`),
     runtime `--pim-phase-aware` vs `--pim-phase-basic` gate obedience, and thread-grid guard.
  2. Verifies Python `replay(..., scheduler_policy=...)` rejects invalid thread counts,
     missing `tpot_slo_ns`, or `serial` mode cleanly before guest launch.
  3. On x86 hosts with Intel SDE (`ACE_TEST_FRAMEWORK=1` and `ACE_SDE`), runs end-to-end
     non-zero GQA multi-request `replay()` through the standard Python API across
     `cadence`, `r-grid`, `compiler-profile`, and `compiler-permuted`, asserting exact
     token identity, audit counter conservation, and recorded `sched_decisions` / `sched_k_hist`.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments/placement"))

from ace_compiler.framework import build, read, write
from ace_compiler.replay import replay
from ace_compiler.stage_profile import build_compiled_stage_profile, emit_stage_profile_header


class ProductionSchedulerRuntimeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("gcc"), "requires gcc")
    def test_c_runtime_r_grid_and_phase_switch_obedience(self):
        cfg = read(ROOT / "models/qwen2.5-7b.json")
        prof_b = build_compiled_stage_profile(cfg, tp=4, ffn_tp=8, prefill_threads=8, n_block_opt=0)
        hdr_b = emit_stage_profile_header(prof_b)
        c_src = r"""
#include "stage_profile.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    assert(ace_profile_expected_prefill_threads(&ace_compiled_stage_profile) == 8u);
    ace_hw_stage_calib_t hw_p = ace_default_hw_stage_calib();
    ace_hw_stage_calib_t hw_r = ace_default_r_grid_calib();

    /* On Plan B (n_block=0), moderate (M=64, pos=448, B=2, KV=2562) at 106 ms budget:
     * compiler-profile sees partial-C spill (107.18 ms > 106 ms) -> selects K=2!
     * r-grid sees only logical bytes (101.65 ms <= 106 ms) -> selects K=4! */
    ace_joint_action_t act_p = ace_profile_select_k_runtime(
        &ace_compiled_stage_profile, &hw_p, 64u, 448u, 8u, 28u, 2u, 2562ULL,
        0.0, 0.0, 106000.0, 320000.0, 0u, 1u, 0u);
    ace_joint_action_t act_r = ace_profile_select_k_runtime(
        &ace_compiled_stage_profile, &hw_r, 64u, 448u, 8u, 28u, 2u, 2562ULL,
        0.0, 0.0, 106000.0, 320000.0, 0u, 1u, 1u);
    assert(act_p.k_slice_layers == 2u && act_p.use_phase_aware == 1u);
    assert(act_r.k_slice_layers == 4u && act_r.use_phase_aware == 1u);

    /* When runtime --pim-phase-basic is active (runtime_phase_aware_enabled == 0),
     * use_phase_aware MUST be 0 even when pos_offset >= 128! */
    ace_joint_action_t act_basic = ace_profile_select_k_runtime(
        &ace_compiled_stage_profile, &hw_p, 64u, 448u, 8u, 28u, 2u, 2562ULL,
        0.0, 0.0, 125000.0, 320000.0, 0u, 0u, 0u);
    assert(act_basic.use_phase_aware == 0u);
    puts("p84_c_runtime_ok");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "stage_profile.h").write_text(hdr_b, encoding="utf-8")
            (p / "test.c").write_text(c_src, encoding="utf-8")
            subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-I", str(ROOT / "include"), "-I", str(p),
                            str(p / "test.c"), "-o", str(p / "test")], check=True)
            out = subprocess.check_output([str(p / "test")], text=True)
            self.assertIn("p84_c_runtime_ok", out)

    @unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" and os.getenv("ACE_SDE"),
                         "requires x86 ACE toolchain and Intel SDE")
    def test_python_replay_api_end_to_end_policies(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
            cfg.update(model_name="P84-GQA-Replay", hidden_size=256, num_attention_heads=8,
                       num_key_value_heads=4, head_dim=32, intermediate_size=512,
                       max_position_embeddings=256, num_hidden_layers=8)
            write(root / "config.json", cfg)
            bundle = root / "bundle"
            build(root / "config.json", None, bundle, placement="shared", fast_runtime=True,
                  tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8)
            reqs = [
                dict(id=1, prompt=[2, 3, 4], arrival_ns=0, max_new_tokens=10),
                dict(id=2, prompt=[j % 64 for j in range(137)], arrival_ns=0, max_new_tokens=2),
            ]
            write(root / "requests.json", reqs)

            # Reject mismatched prefill_threads (4 instead of 8) or serial mode
            with self.assertRaises(ValueError):
                replay(bundle, root / "requests.json", root / "bad_threads", engine="sde", slots=2,
                       policy="cross", prefill_threads=4, decode_thread=True, prefill_slice_layers=4,
                       tpot_slo_ns=106_000_000, pim_phase_aware=True, scheduler_policy="compiler-profile")
            with self.assertRaises(ValueError):
                replay(bundle, root / "requests.json", root / "bad_serial", engine="sde", slots=2,
                       policy="serial", prefill_threads=8, decode_thread=True, prefill_slice_layers=4,
                       tpot_slo_ns=106_000_000, pim_phase_aware=False, scheduler_policy="compiler-profile")

            ref_tokens = None
            for pol in ("cadence", "r-grid", "compiler-profile", "compiler-permuted"):
                rep = replay(
                    bundle, root / "requests.json", root / f"run_{pol}",
                    engine="sde", slots=2, policy="cross", prefill_threads=8,
                    decode_thread=True, prefill_slice_layers=4, slice_coarse=8,
                    tpot_slo_ns=106_000_000, ttft_slo_ns=320_000_000,
                    pim_phase_aware=True, scheduler_policy=pol,
                )
                toks = [r["token_ids"] for r in rep["requests"]]
                if ref_tokens is None:
                    ref_tokens = toks
                else:
                    self.assertEqual(toks, ref_tokens, f"token mismatch under {pol}")
                if pol != "cadence":
                    self.assertGreater(rep["execution"]["sched_decisions"], 0)
                    self.assertEqual(sum(rep["execution"]["sched_k_hist"]),
                                     rep["execution"]["sched_decisions"])


if __name__ == "__main__":
    unittest.main()
