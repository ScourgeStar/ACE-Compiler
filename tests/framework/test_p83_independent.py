"""Fast invariants for the runtime-only comparator and K ranking."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/placement"))
import p83_independent as audit


class PublicGridTests(unittest.TestCase):
    def test_runtime_geometry_and_bytes(self):
        cfg = json.loads((ROOT / "models/qwen2.5-7b.json").read_text())
        with patch.object(audit.ep, "load_or_compile_mlir_variants", side_effect=AssertionError):
            v4 = audit.public_grid(cfg, ftp=4)
            v8 = audit.public_grid(cfg, ftp=8)
        self.assertEqual([p["attn_groups"] for p in v8["buckets"]], [1,2,2])
        self.assertEqual([p["ffn_groups"] for p in v8["buckets"]], [1,1,1])
        self.assertEqual([p["ffn_groups"] for p in v4["buckets"]], [1,2,2])
        self.assertEqual(v8["decode"], v4["decode"])
        self.assertEqual(v8["decode"]["weight_bytes_per_layer"], 466092032)
        self.assertEqual(v8["buckets"][2]["stages"]["qkv"]["dram_read_bytes"], 71602176)
        self.assertNotIn("mlir_verified", v8)

    def test_limits_and_ties(self):
        # K4 can be the only candidate satisfying both constraints.
        self.assertEqual(audit.choose({2:(81000,1),4:(100000,1),8:(140000,1)}, 100), 4)
        # No joint feasible action. Prefer the only one meeting the gap limit.
        self.assertEqual(audit.choose({2:(81000,1),4:(100000,1),8:(140000,1)}, 90), 2)
        self.assertEqual(audit.choose({2:(20000,1),4:(40000,1),8:(80000,1)}, 90), 2)


if __name__ == "__main__":
    unittest.main()
