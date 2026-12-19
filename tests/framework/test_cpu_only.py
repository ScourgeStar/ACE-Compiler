"""Exercise the CPU Decode backend without a simulator or an ACE processor."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class CpuOnlyTests(unittest.TestCase):
    def test_cacheable_panel_gemv_and_attention(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "cpu-only"
            ops = Path(temp) / "ops.o"
            cc = [os.environ.get("CC", "cc"), "-std=c11", "-O2", "-ffp-contract=off",
                  "-ffunction-sections", "-I", root / "include", "-DACE_CPU_ONLY=1",
                  "-DACE_PANEL_WEIGHTS=1", "-DACE_GEM5_DOORBELL", "-DACE_ADDRESSED_PIM"]
            # The legacy software oracle in ace_nn_ops.c is unused here.
            subprocess.run([*cc, "-c", root / "runtime/ace_nn_ops.c", "-o", ops], check=True)
            # Retain the full Decode path while dropping unused legacy routines.
            subprocess.run([*cc, "-Wall", "-Wextra", "-Werror",
                            "-Wl,--gc-sections,-u,ace_advance_decode_batch",
                            Path(__file__).with_suffix(".c"), root / "runtime/ace_addressed_pim.c",
                            root / "runtime/ace_decode_progress.c", ops, "-lm", "-o", binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == "__main__":
    unittest.main()
