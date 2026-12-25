"""Panel32 schedule selection, including 7B GQA, partial panels and strided views."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.framework import OPT, read
from ace_compiler.stage_profile import parse_mlir_access_profiles
from ace_compiler.tensor_kernels import _tensor_funcs
from ace_compiler.weights import normalize_config


PLAN = dict(prefill_channel_mask=15, pim_channel_mask=15, pipeline_mode=1)
CFG = normalize_config(read(ROOT/"models/qwen2.5-7b.json"))


def emit(m, cfg=CFG, **opts):
    return "module {\n"+"\n".join(_tensor_funcs(cfg, m, PLAN, 4, 8, **opts))+"\n}\n"


def lower(text):
    with tempfile.TemporaryDirectory() as td:
        ir = Path(td)/"tensor.mlir"
        ir.write_text(text)
        return subprocess.run([OPT, ir, "--ace-prefill-tile-blocking", "--ace-kv-layout-fusion",
                               "--ace-schedule-prefetch", "--ace-emit-access-profile"],
                              text=True, capture_output=True)


class PanelCodegenTests(unittest.TestCase):
    def test_opt_in_does_not_change_weight_abi(self):
        base = emit(16)
        self.assertNotIn("ace.group_panel32", base)
        grouped = emit(16, group_panels=True)
        self.assertEqual(grouped.replace(", ace.group_panel32", ""), base)
        self.assertIn("strided<[606208, 64, 32, 1]>", grouped)
        self.assertEqual(emit(32), emit(32, prefer_single_k=True))
        self.assertEqual(emit(64), emit(64, prefer_single_k=True))
        large = dict(CFG, hidden_size=8192)
        self.assertEqual(emit(16, large), emit(16, large, prefer_single_k=True))

    @unittest.skipUnless(OPT.is_file(), "requires ace-opt")
    def test_actual_mlir_grids_and_k(self):
        for m, width in ((16, 8), (32, 4), (64, 2)):
            result = lower(emit(m, group_panels=True, prefer_single_k=True))
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            kernels = parse_mlir_access_profiles(result.stdout)
            for name, p in kernels.items():
                expected = 4 if m == 16 and name in ("gate", "up") else width
                self.assertEqual(p["tile_n_blocks"], expected)
                self.assertEqual(p["panel32_group"], expected//2)
                if m == 16:
                    self.assertEqual((p["k_splits"], p["apack_repacks"]), (1, 1))
        # 9 panels per FFN worker, so wider grouping would overrun the last panel.
        odd = lower(emit(16, dict(CFG, intermediate_size=2304), group_panels=True))
        self.assertEqual(odd.returncode, 0, odd.stderr[-500:])
        self.assertEqual(parse_mlir_access_profiles(odd.stdout)["gate"]["panel32_group"], 1)

    @unittest.skipUnless(OPT.is_file(), "requires ace-opt")
    def test_no_fallback_to_unused_b(self):
        result = lower(emit(16, group_panels=True).replace("{ace.weights_vnni2}", "", 1))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("needs a complete panel32 weight view", result.stderr)


if __name__ == "__main__":
    unittest.main()
