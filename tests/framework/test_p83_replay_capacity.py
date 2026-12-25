"""Exercise the C replay reader and event recorder without SDE or gem5."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

PROBE = r"""
#include "replay.c"

enum ace_scheduler_policy ace_scheduler_policy;
uint64_t ace_tpot_slo_ns;

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    ace_scheduler_policy = atoi(argv[1]);
    ace_tpot_slo_ns = atoi(argv[2]);
    ace_compiled_model_profile_t profile = {.num_layers=28};
    ace_program_t p = {.cfg={.chunk_m=64, .num_layers=28}, .max_positions=128,
                       .vocab_size=16, .prefill_slice_layers=atoi(argv[3]),
                       .stage_profile=atoi(argv[4]) ? &profile : NULL};
    trace_t t = {0};
    if (read_trace(stdin, &p, &t)) return 1;
    uint32_t remaining = 1;
    for (int i = 0; i < atoi(argv[5]); ++i) {
        uint32_t begin = 2u * (i % 14);
        ace_step_t s = {.epoch=i, .prefill=1, .chunk=1,
                        .layer_begin=begin, .layer_end=begin+2};
        if (record_step(&t, &s, i, i+1, &remaining)) return 3;
    }
    printf("%zu %zu\n", t.max_events, t.nevents);
    return 0;
}
"""


@unittest.skipUnless(shutil.which("gcc"), "requires gcc")
class ReplayCapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.probe = Path(tmp.name) / "probe"
        # Discard the unused stream entry points so no inference backend is needed.
        subprocess.run(["gcc", "-std=c11", "-ffunction-sections", "-Wl,--gc-sections",
                        "-I", ROOT / "include", "-I", ROOT / "tools/ace-run",
                        "-x", "c", "-", "-o", cls.probe], input=PROBE, text=True, check=True)

    def probe_trace(self, policy, slo, width, profile, steps=0, prompt=1, tokens=1):
        header = struct.pack("<7IQ", 0x41434554, 1, 1, 1, 128, 0, 1, 4096)
        request = struct.pack("<4I2Q", 1, prompt, tokens, 0xffffffff, 0, 2**64-1)
        args = [str(v) for v in (policy, slo, width, profile, steps)]
        return subprocess.run([self.probe, *args], input=header+request+bytes(4*prompt),
                              capture_output=True)

    def test_compiler_can_shrink_initial_slice_to_two(self):
        for policy in (1, 2):
            for width in (4, 8):
                with self.subTest(policy=policy, width=width):
                    run = self.probe_trace(policy, 100, width, 1, steps=14)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout.split(), [b"14", b"14"])
                    tail = self.probe_trace(policy, 100, width, 1, prompt=65, tokens=3)
                    self.assertEqual(tail.stdout.split(), [b"30", b"0"])

    def test_compiler_rejects_missing_requirements(self):
        for policy in (1, 2):
            for args in ((100, 4, 0), (0, 4, 1), (100, 0, 1)):
                with self.subTest(policy=policy, args=args):
                    run = self.probe_trace(policy, *args)
                    self.assertEqual(run.returncode, 1)
                    self.assertIn(b"compiler replay requires", run.stderr)

    def test_cadence_budget_is_unchanged(self):
        for slo, width, expected in ((0, 0, 1), (0, 4, 7), (100, 4, 7)):
            run = self.probe_trace(0, slo, width, 0)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(int(run.stdout.split()[0]), expected)


if __name__ == "__main__":
    unittest.main()
