"""Mode C report checks and optional SDE gate on 13950hx.

Run ACE_TEST_SDE=1 python3 -B tests/regression/test_exp2_mode_c.py to include
the compiler build, nonuniform element checks and wrong-binary controls.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "exp2_pipeline_modes"


class ModeCTest(unittest.TestCase):
    def test_matched_placement_and_legacy_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            for place, baseline in (("shared", 120), ("iso22", 150)):
                for variant in ("fused", "unfused"):
                    run = tmp / f"ddr5_s4096_modeC_{variant}_{place}"
                    run.mkdir()
                    fused = variant == "fused"
                    guest = dict(kv_panel_cols=64, kv_fused=int(fused), kv_publishes=4,
                                 mode="mode_c" if fused else "mode_c_unfused", kv0=0x3ff3,
                                 b_dec=1, s_dec=4096, layers=2, prefill_ttft_us=90, barrier_wait_us=0)
                    data = dict(roi_us=100 if fused else baseline, guest_metrics=guest,
                                placement="shared_ddr" if place == "shared" else "isolated_ch")
                    (run / "summary.json").write_text(json.dumps(data))
            legacy = tmp / "ddr5_s16384_modeC_unfused_iso22"
            legacy.mkdir()
            (legacy / "summary.json").write_text('{"roi_us": 500, "guest_metrics": {"kv0": 16336}}')
            report = tmp / "report.md"
            subprocess.run([sys.executable, "-B", EXP / "parse_exp2_results.py", tmp, report],
                           cwd=tmp, check=True)
            text = report.read_text(encoding="utf-8")
            self.assertIn("shared | fused | 100.0 | 90.0 | 0.0 | 1.200x", text)
            self.assertIn("iso22 | fused | 100.0 | 90.0 | 0.0 | 1.500x", text)
            self.assertIn("16384 | iso22 | unfused | EXCLUDED", text)

    @unittest.skipUnless(os.environ.get("ACE_TEST_SDE") == "1", "Set ACE_TEST_SDE=1 on 13950hx")
    def test_sde_gate(self):
        with tempfile.TemporaryDirectory(prefix="ace-mode-c-") as folder:
            tmp = Path(folder)
            build = tmp / "build"
            cfg = dict(os.environ, EXP2_BUILD_DIR=str(build), EXP2_OUT_DIR=str(tmp / "results"))
            log = subprocess.check_output(["bash", EXP / "run_exp2_modes.sh", "--sde-only"],
                                          cwd=tmp, env=cfg, text=True)
            for pattern in ("constant", "nonuniform"):
                self.assertEqual(log.count(f"pattern={pattern} mismatches=0/65536 publishes=4"), 2, log)
            env_file = ROOT / "scripts" / "env_13950hx.sh"
            sde = subprocess.check_output(["bash", "-c", 'source "$1"; printf %s "$ACE_SDE"',
                                           "bash", env_file], env=cfg, cwd=tmp, text=True)
            for elf, mode in (("exp2_sde_elf", "mode_c_unfused"), ("exp2_unfused_sde_elf", "mode_c")):
                result = subprocess.run([sde, "-future-ag", "--", build / elf, mode,
                                         "1", "16384", "0xC", "0", "2"],
                                        cwd=tmp, env=cfg, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("fusion setting disagree", result.stderr)


if __name__ == "__main__":
    unittest.main()
