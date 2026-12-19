"""Run python3 tests/cross_request/test_hal.py on a POSIX host with a C compiler."""

import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest


class AddressedPimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = Path(tmp.name) / "test_hal"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall",
                        "-Wextra", "-Werror", "-I", root / "include",
                        Path(__file__).with_suffix(".c"), root / "runtime/ace_addressed_pim.c",
                        "-o", cls.binary], check=True)

    def test_qk_pv_and_slot_reuse(self):
        subprocess.run([self.binary, "valid"], check=True)

    def test_rejected_operations(self):
        cases = {
            "stale-owner": "stale KV dependency",
            "qk-length": "stale KV dependency",
            "pv-length": "stale KV dependency",
            "wait-length": "unexpected completion",
            "bad-column": "stale KV dependency",
            "bad-kv-offset": "out of window",
            "bad-weight-offset": "out of window",
            "busy-release": "release of inactive or busy slot",
            "overlap": "overlapping KV",
            "shrink": "invalid KV publication",
            "over-capacity": "invalid KV publication",
            "owner-change": "invalid KV publication",
        }
        for case, error in cases.items():
            with self.subTest(case=case):
                result = subprocess.run([self.binary, case], text=True, capture_output=True)
                self.assertEqual(result.returncode, 128 + signal.SIGABRT, result.stderr)
                self.assertIn(f"addressed PIM error: {error}", result.stderr)


if __name__ == "__main__":
    unittest.main()
