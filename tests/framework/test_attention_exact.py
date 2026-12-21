"""Run the AVX implementation against a non-vectorized scalar reference."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires SDE")
class AttentionExactTests(unittest.TestCase):
    def test_avx_and_scalar(self):
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td)/"avx.o"
            exe = Path(td)/"probe"
            flags = ["gcc", "-std=c11", "-O3", "-ffp-contract=off", "-fno-tree-vectorize",
                     "-ffunction-sections", "-I", ROOT/"include"]
            subprocess.run([*flags, "-mavx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
                            *(f"-ffixed-xmm{i}" for i in range(16, 32)),
                            "-c", ROOT/"runtime/ace_nn_ops_avx10.c", "-o", obj], check=True)
            subprocess.run([*flags, "-Wall", "-Wextra", "-Werror", "-Wl,--gc-sections",
                            Path(__file__).with_suffix(".c"), obj, "-lm", "-o", exe], check=True)
            subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", exe], check=True)


if __name__ == "__main__":
    unittest.main()
