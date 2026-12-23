"""Numerical and ownership checks for the P6 timing fixtures.

Source scripts/framework_env.sh before running this file on the lab host.
SDE covers the CPU and functional PIM backend. No performance is inferred.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path[:0] = [str(ROOT / "python"), str(HERE)]

import bench_p6_7b as bench
from ace_compiler.framework import build, write


class SmallBatchMatrix(unittest.TestCase):
    def test_four_way_controls(self):
        cases = bench.make_cases(ROOT, "p61_small_batch")
        self.assertEqual(len(cases), 12)
        for b, pos, kv in [(1, 320, 1280), (2, 448, 1280), (1, 960, 4032)]:
            group = [t for t in cases if t[8:12] == (64, b, kv, pos)]
            self.assertEqual({t[7] for t in group}, {"prefill", "decode", "serial", "cross"})
            self.assertEqual(len({t[2:7] + t[8:] for t in group}), 1)
            self.assertEqual(group[0][12:16], (9, 8, 1, 1))


@unittest.skipUnless(os.environ.get("ACE_SDE"), "source scripts/framework_env.sh for SDE")
class NumericSDE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.cc = ["gcc", "-std=c11", "-O2", "-ffp-contract=off", "-pthread",
                  "-DACE_ADDRESSED_PIM", "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
                  "-I", ROOT / "include"]
        cls.avx = cls.work / "ace_nn_ops_avx10.o"
        subprocess.run(["gcc", "-std=c11", "-O3", "-ffp-contract=off", "-mavx512f",
                        "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
                        *(f"-ffixed-xmm{i}" for i in range(16, 32)), "-fno-tree-vectorize",
                        "-I", ROOT / "include", "-c", ROOT / "runtime/ace_nn_ops_avx10.c",
                        "-o", cls.avx], check=True)

    def sde(self, binary, *args):
        return subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", binary, *map(str, args)],
                              text=True, check=True, stdout=subprocess.PIPE, timeout=120).stdout

    def test_softmax_long_context_midpoint(self):
        binary = self.work / "softmax"
        subprocess.run([*self.cc, Path(__file__).with_name("p6_softmax_reference.c"),
                        *(ROOT / f"runtime/ace_{m}.c" for m in ("nn_ops", "kv_pool", "doorbell")),
                        self.avx, "-lm", "-o", binary], check=True)
        self.assertIn("78 rows bitwise equal", self.sde(binary))

    def test_lm_head_winner_and_cross_shard_tie(self):
        binary = self.work / "lm_head"
        modules = ("addressed_pim", "nn_ops", "kv_pool", "doorbell")
        subprocess.run([*self.cc, "-DQWEN7B_VOCAB=256u", "-DQWEN7B_D=64u",
                        HERE / "qwen7b_lmhead_driver.c",
                        *(ROOT / f"runtime/ace_{m}.c" for m in modules),
                        self.avx, "-lm", "-o", binary], check=True)
        for fixture, best in (("last", 255), ("tie", 63)):
            for mode, threads in (("cpu_1c", 1), ("cpu_4c", 4), ("cpu_8c", 8), ("pim_4ch", 1)):
                with self.subTest(fixture=fixture, mode=mode):
                    out = self.sde(binary, mode, 4, threads, 1 << 20, fixture)
                    report = json.loads(out.split("ACE_LMHEAD_JSON ")[1])
                    self.assertEqual(report["tokens"], [best - i for i in range(4)])

    @unittest.skipUnless(os.environ.get("ACE_TEST_P6_DRIVERS"), "set ACE_TEST_P6_DRIVERS=1")
    def test_disjoint_batches_across_layer_skew(self):
        cfg = dict(bench.QWEN7B_2L_CFG, hidden_size=128, num_attention_heads=4,
                   num_key_value_heads=4, head_dim=32, intermediate_size=256, vocab_size=128)
        path = self.work / "config.json"
        write(path, cfg)
        modules = ("addressed_pim", "transformer_layer", "scheduler", "decode_progress",
                   "nn_ops", "kv_pool", "doorbell", "tensor")
        for layout in ("shared_t4_f8", "ghalf_t4_f8", "sel_l1_t4_f8"):
            bundle = self.work / layout
            opts = dict(bench.BUNDLES[layout])
            if opts["placement"] == "selective":
                opts["replica_budget_bytes"] = 2 * 128 * (4 * 128 + 3 * 256)
            build(path, None, bundle, fast_runtime=True, tail_tiles=True, skip_weights=True, **opts)
            binary = bundle / "driver-sde"
            subprocess.run([*self.cc, "-DACE_INFERENCE_ROPE_RNE", "-DACE_TENSOR_PARALLEL=4",
                            "-DACE_FFN_TENSOR_PARALLEL=8", "-include", bundle / "placement.h",
                            "-I", bundle, HERE / "qwen7b_tp_driver.c",
                            *(ROOT / f"runtime/ace_{m}.c" for m in modules),
                            bundle / "model.o", *(bundle / f"tensor_m{m}.o" for m in (16, 32, 64)),
                            self.avx, "-lm", "-o", binary], check=True)
            for mode in ("serial", "cross"):
                with self.subTest(layout=layout, mode=mode):
                    out = self.sde(binary, mode, 16, 2, 16, 1, 8, 1, "fused", 4, 4 << 20)
                    record = json.loads(out.split("ACE_TP_JSON ")[1])
                    self.assertEqual(record["independent_decode_requests"], 8)
                    self.assertEqual(record["commands"], (7 + 2 * 2 * 4) * 2 * 4)
            # The model fits at S16 but 8 independent histories at S4096
            # overflow a 4 MiB window. Reject rather than aliasing the slots.
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                self.sde(binary, "cross", 16, 2, 4096, 1, 8, 1, "fused", 4, 4 << 20)
            self.assertEqual(failure.exception.returncode, 2)


if __name__ == "__main__":
    unittest.main()
