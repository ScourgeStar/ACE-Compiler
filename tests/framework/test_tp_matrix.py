"""Check the shared workload and extraction of the first gem5 ROI."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/placement"))
import bench_tp_matrix as bench


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_default_qwen_plan_only(self):
        out = self.root / "qwen"
        bench.main(["--out", out.as_posix()])
        matrix = bench.read(out / "matrix.json")
        self.assertEqual(len(matrix["bundles"]), 12)
        self.assertEqual(len(matrix["cases"]), 64)
        self.assertFalse((out / "summary.json").exists())
        for case in matrix["cases"]:
            m, tp = map(int, case["grid"].split("x"))
            self.assertEqual(case["num_cores"], m*tp + 1)
            self.assertEqual(case["slices_per_chunk"], 7 if case["prefill_slice_layers"] else 1)
            expected = dict(shared=0, g4=4, half=14, selective=14)
            self.assertEqual(case["layer_skew"], expected[case["placement"]])
            plan = matrix["bundles"][case["bundle"]]["placement"]
            self.assertEqual(plan["projection_bytes"], 13_050_576_896)
            if case["placement"] == "selective":
                self.assertGreater(case["replica_bytes"], 0)
                self.assertLessEqual(case["replica_bytes"], plan["projection_bytes"]//8)
            else:
                self.assertEqual(case["replica_bytes"], 0)

    def test_no_changing_trace_or_false_grouping(self):
        trace = self.root / "trace.json"
        bench.write(trace, [dict(id=1, arrival_ns=10, prompt=[1], max_new_tokens=3)])
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            bench.main(["--out", str(self.root / "timed"), "--trace", str(trace)])
        with self.assertRaisesRegex(ValueError, "both channel pools"):
            bench.main(["--out", str(self.root / "tiny"), "--placements", "g4",
                        "--config", str(ROOT / "models/qwen-tiny-cross.json")])
        with self.assertRaisesRegex(ValueError, "4x1 grid"):
            bench.main(["--out", str(self.root / "bad"), "--grids", "1x4",
                        "--attention-orders", "zigzag"])

    def test_attention_orders_are_paired_only_on_m_split(self):
        out = self.root / "orders"
        bench.main(["--out", str(out), "--grids", "4x1", "1x4", "--placements", "shared",
                    "--slices", "4", "--attention-orders", "fused", "contiguous", "zigzag"])
        cases = bench.read(out / "matrix.json")["cases"]
        self.assertEqual([(r["grid"], r["attention_order"], r["policy"]) for r in cases],
                         [(g, o, p) for g, o in (("4x1", "fused"), ("4x1", "contiguous"),
                                                ("4x1", "zigzag"), ("1x4", "fused"))
                          for p in ("serial", "cross")])

    def test_first_roi_only_and_required_counters(self):
        def block(channels):
            counters = {"bytesRead::total": 1024, "bytesWritten::total": 512,
                        "hostPktsBlockedByPim": 2, "busUtil": 3.5}
            rows = [f"board.memory.mem_ctrl{i}.dram.{name} {value+i}\n"
                    for i in range(channels) for name, value in counters.items()]
            return ("---------- Begin Simulation Statistics ----------\n" + "".join(rows)
                    + "---------- End Simulation Statistics   ----------\n")
        stats = bench.roi_traffic(block(4) + block(2))
        self.assertEqual(stats["bus_util_pct_mean"], 5.0)
        self.assertEqual(stats["dram_read_bytes"], 4102)
        self.assertEqual(stats["dram_write_bytes"], 2054)
        self.assertEqual(stats["host_blk"], 14)
        with self.assertRaisesRegex(ValueError, "channel counters"):
            bench.roi_traffic(block(3) + block(4))

    @unittest.skipUnless(os.environ.get("ACE_TEST_FRAMEWORK") == "1", "needs ACE and SDE")
    def test_sde_comparison_and_reuse(self):
        cfg = bench.read(ROOT / "models/qwen-tiny-cross.json")
        cfg.update(num_key_value_heads=4)
        path = self.root / "tiny.json"
        bench.write(path, cfg)
        args = ["--config", str(path), "--engine", "sde", "--weights", "synthetic",
                "--memory-gib", "2", "--placements", "shared", "--slices", "0", "1"]
        out = self.root / "small"
        bench.main([*args, "--out", str(out), "--grids", "1x4"])
        rows = bench.read(out / "summary.json")
        self.assertEqual([r["paired_steps"] for r in rows], [0, 1, 0, 2])
        self.assertTrue(all(r["layers_by_grid"] == {"1x4": 4} for r in rows))
        self.assertTrue(all(r["logical_partial_write_bytes"] == 4*2*64*128*4*4 for r in rows))
        self.assertEqual(len({r["token_hash"] for r in rows}), 1)
        self.assertTrue(all("roi_ticks" not in r and "serial_over_cross" not in r for r in rows))
        other = self.root / "other"
        bench.main([*args, "--out", str(other), "--grids", "2x4",
                    "--reuse-bundles", str(out / "bundles")])
        self.assertEqual([r["token_hash"] for r in rows],
                         [r["token_hash"] for r in bench.read(other / "summary.json")])


if __name__ == "__main__":
    unittest.main()
