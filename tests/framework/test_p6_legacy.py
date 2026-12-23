"""P6 must reject a P5 cadence deployment even when the weights match."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.cadence import fit_cadence
from ace_compiler.framework import build, digest, read
from ace_compiler.weights import normalize_config


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or os.getenv("ACE_TEST_P5_CADENCE") == "1",
                     "requires the current ACE toolchain")
class LegacyDeploymentTests(unittest.TestCase):
    def test_current_build_rejects_frozen_p5_guest(self):
        config = HERE / "p5_depth28_config.json"
        training = read(HERE / "p5_depth28_train.json")
        plan = fit_cadence(normalize_config(read(config)), training, read(HERE / "p5_design.json"))
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "bundle_shared_t4"
            with self.assertRaisesRegex(ValueError, "cadence training weights or guest executable changed"):
                build(config, None, bundle, deployment=plan)
            self.assertEqual(digest(bundle / "weights.bin"), training["weights_sha256"])
            self.assertNotEqual(digest(bundle / "ace-gem5"), training["elf_sha256"])
            self.assertFalse((bundle / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
