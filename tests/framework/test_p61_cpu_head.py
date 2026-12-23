"""Synthetic CPU receipts with the checked PIM B1 control. No gem5 dependency."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/placement")]
import p61_cpu_head as audit


def config(n):
    guest = "/tmp/ace-lmhead-abcdefgh/qwen7b-lmhead-gem5"
    parts = ["[board]", "cache_line_size=64", "mem_mode=timing", "[board.clk_domain]", "clock=500",
             "[board.processor.clk_domain]", "clock=500", "[program]", f"executable={guest}",
             f"cmd={guest} cpu_{n}c 1 {n} 1342177280", "[board.cache_hierarchy.pim_doorbell]",
             "pim_window_base=0", "pim_window_bytes=1342177280", "pim_cacheable_io=true",
             "pim_detail=true", "pim_reduction_lanes=16", "pim_reduction_stage=1000"]
    for i in audit.suffixes(n):
        parts += [f"[board.processor.cores{i}.core]", "type=BaseO3CPU"]
        for name, size in (("l1icaches", 32768), ("l1dcaches", 32768), ("l2caches", 524288)):
            parts += [f"[board.cache_hierarchy.{name}{i}]", f"size={size}"]
    for i in range(4):
        parts += [f"[board.memory.mem_ctrl{i}.dram]", f"range=0:4294967296:{i}:64:128",
                  "addr_mapping=RoRaBaCoCh", "enable_ddr_dimm_pim=true", "pim_granularity=rank",
                  "pim_rank_stagger=false", "pim_dual_row_buffer=false", "pim_internal_bw_mult=4.0",
                  "pim_gflops_per_rank=128.0", *(f"{k}={v}" for k, v in audit.DRAM.items())]
    return "\n".join(parts)+"\n"


def synthetic(root, source, n):
    run = root/"runs"/audit.tag(n)
    run.mkdir(parents=True)
    path = run/"config.ini"
    path.write_text(config(n))
    audit.check_config(path, n)
    ticks = 156_000_000_000//n
    us = ticks/1e6
    guest = dict(mode=f"cpu_{n}c", vocab=152064, d=3584, batch=1, threads=n, sink=0, tokens=[0],
                 embed_us=2., norm_us=10., lm_head_us=us-13., total_us=us-1., argmax_us=0.)
    (run/"guest.bin").write_text("ACE_LMHEAD_JSON "+json.dumps(guest)+"\n")
    counts = dict.fromkeys(audit.COUNTERS+audit.EXTRA, 0)
    counts.update({"pimRefreshCount": ticks//1950000, "bytesRead::total": 272498688, "bytesWritten::total": 64})
    roi = ["---------- Begin Simulation Statistics ----------", f"simTicks {ticks}", "simFreq 1000000000000"]
    for i in audit.suffixes(n):
        roi.append(f"board.processor.cores{i}.core.commitStats0.committedInstType::MatrixOP 0")
    for i in range(4):
        roi.extend(f"board.memory.mem_ctrl{i}.dram.{k} {v}" for k, v in counts.items())
    roi.extend(["---------- End Simulation Statistics ----------", "simTicks 1"])
    (run/"stats.txt").write_text("\n".join(roi))
    metrics = dict(pim_wait_host_ticks=0, pim_ops_submitted=0, pim_chunks_completed=0,
                   dram_read_bytes_per_ch=[272498688]*4, dram_read_bytes_total=1089994752,
                   dram_write_bytes_per_ch=[64]*4, dram_write_bytes_total=256)
    raw = dict(guest_args=[guest["mode"], "1", str(n), "1342177280"], num_cores=n, cpu_only=True,
               dram="ddr5_4ch", placement="shared_ddr", pim_window_pa=None, weight_alias_va=None,
               mem_bytes=4294967296, pim_window_bytes=1342177280, pim_quantum_divisor=8, private_l2=True,
               addressed_pim=True, pim_cacheable_io=True, wide_pim=True, wide_mmio=True, pim_detail=True,
               roi_begin_tick=500, roi_end_tick=ticks+500, roi_us=us, roi_metrics=metrics,
               detail_counters=dict(pimRankJobs=0, pimDetailedCommands=0), ring_counters=dict(pimRingCommands=0))
    (run/"summary.json").write_text(json.dumps(raw))
    receipt = dict(inputs=audit.inputs(source, n), sha256={k: audit.digest(run/k) for k in audit.FILES})
    (run/"receipt.json").write_bytes((json.dumps(receipt, indent=2)+"\n").encode())
    return audit.completed(root, source, n)


class CPUHead(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ref = audit.read(audit.head.ARCHIVE)
        self.source = self.ref["source"]
        self.arms = {audit.tag(n): synthetic(self.root, self.source, n) for n in audit.CORES}
        self.arms[audit.PIM] = self.ref["evidence"][audit.PIM]

    def test_same_guest_four_way_comparison(self):
        data = audit.report(self.ref, self.arms)
        audit.check(json.loads(json.dumps(data)))
        self.assertEqual([r["cores"] for r in data["rows"]], [1, 4, 8, 1])
        self.assertEqual(data["profile"]["nominal_external_GB_s"], 70.4)
        for row in data["rows"]:
            m = data["measurements"][row["tag"]]
            if row["tag"] == audit.PIM:
                self.assertFalse(m["argmax_in_lm_head_ms"])
                self.assertEqual(m["active_pim_ranks"], 8)
                self.assertEqual(m["pim_macs"], 544997376)
                self.assertGreater(row["argmax_ms"], 0)
            else:
                self.assertTrue(m["argmax_in_lm_head_ms"])
                self.assertEqual(m["cpu_threads"], row["cores"])
                self.assertEqual(m["host_read_bytes"], 1089994752)
                self.assertEqual(data["cpu_over_pim_roi"][row["tag"]], row["roi_ms"]/data["rows"][-1]["roi_ms"])
        data["profile"]["dram_parameters"]["tBURST"] = 1000
        with self.assertRaisesRegex(ValueError, "comparison"):
            audit.check(data)

    def test_reject_wrong_config(self):
        path = self.root/"runs"/audit.tag(4)/"config.ini"
        for old, new in (("clock=500", "clock=250"), ("cpu_4c 1 4", "cpu_4c 1 1"),
                         ("pim_internal_bw_mult=4.0", "pim_internal_bw_mult=16.0"),
                         ("tBURST=3632", "tBURST=2000"), ("524288", "262144")):
            with self.subTest(case=old), self.assertRaises(ValueError):
                path.write_text(config(4).replace(old, new))
                audit.check_config(path, 4)

    def test_reject_unmatched_arms_and_guest(self):
        with patch.dict(self.arms, {audit.PIM: self.ref["evidence"][audit.head.tag(2)]}):
            with self.assertRaisesRegex(ValueError, "different B1"):
                audit.report(self.ref, self.arms)
        self.arms[audit.tag(1)]["artifacts"]["stats.txt"] = "0"*64
        with self.assertRaisesRegex(ValueError, "receipt"):
            audit.report(self.ref, self.arms)
        del self.arms[audit.tag(1)]
        with self.assertRaisesRegex(ValueError, "three CPU"):
            audit.report(self.ref, self.arms)

    def test_reject_counter_and_timing_corruption(self):
        e = self.arms[audit.tag(8)]
        for k, v in (("pimMacOps", [1]*4), ("pimRefreshCount", [0]*4), ("bytesRead::total", [64]*4),
                     ("pimRefreshDeadlineMisses", [1]*4), ("pimDqTransferBytes", [1]*4)):
            with self.subTest(counter=k), patch.dict(e["channels"], {k: v}), self.assertRaises(ValueError):
                audit.cpu_timing(self.source, 8, e)
        for k, v in (("batch", 2), ("threads", 1), ("tokens", [1]), ("argmax_us", 1.), ("total_us", 0.)):
            with self.subTest(field=k), patch.dict(e["guest"], {k: v}), self.assertRaises(ValueError):
                audit.cpu_timing(self.source, 8, e)

    def test_incomplete_or_tampered_run_never_launches(self):
        run = self.root/"runs"/audit.tag(8)
        with patch.object(audit.bench.subprocess, "run") as launch:
            (run/"stats.txt").write_text("")
            with self.assertRaises(ValueError):
                audit.completed(self.root, self.source, 8)
            (run/"receipt.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing completed"):
                audit.completed(self.root, self.source, 8)
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
