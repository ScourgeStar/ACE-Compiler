"""Independent synthetic counter fixtures, no builds, SSH or gem5."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parents[2]/"experiments/placement"
sys.path.insert(0, str(HERE))
import p8_verify as audit
from bench_p6_7b import QWEN7B_2L_CFG


class P8Audit(unittest.TestCase):
    def setUp(self):
        # One MHA case with unequal depth, a 17-row tail and one unpaired
        # final KV row. Neither max(S) nor an all-even approximation suffices.
        self.case = dict(case="mixed", stage="test", valid=17, padded_m=32, pos=128, p_start=24,
                         p_layers=4, d_layers=28, groups=1, input_kv=[16, 21], batch=2, gate=True)
        self.cfg = dict(json.loads((HERE/"p6_grid_config.json").read_bytes()),
                        max_position_embeddings=4096, num_hidden_layers=28)
        prog = "/tmp/ace-p8-o3-abcdefgh/qwen7b-tp-gem5"
        args = "cross00 17 2 21 128 8 1 fused 1 1342177280 1 24 4 28 16,21"
        self.ini = (f"[guest]\nexecutable={prog}\ncmd={prog} {args}\n"
                    "[board.clk_domain]\nclock=500\n[board.processor.clk_domain]\nclock=500\n")
        self.guest = dict(mode="cross", m=17, valid=17, padded_m=32, pos_offset=128,
                          b=2, s_kv=21, input_kv=[16, 21], p_threads=8, d_thread=1, attn_order="fused",
                          dec_batches=1, phase_mode=1, gate_enabled=1, p_begin=24, p_count=4, d_count=28,
                          commands=644, independent_decode_requests=2, sink=.5, prefill_ovlp_ticks=20000000,
                          barrier_us=5, gate_wait_us=8, prefill_us=60, decode_us=55,
                          **dict.fromkeys(audit.PHASES, 8))
        self.stats = dict(simTicks=90000000, finalTick=91000000, simFreq=10**12)
        for i, core in enumerate(audit.CORES):
            self.ini += (f"[{core}]\ntype=BaseO3CPU\nnumPhysMatRegs=64\n[{core}.decoder]\n"
                         f"enable_ace_o3=true\n[{core}.isa]\nenable_ace_o3=true\n"
                         f"[board.cache_hierarchy.l2caches{i}]\nsize=524288\n")
            for op, lat, issue in (("MatrixOP", 8, 2), ("MatrixMov", 1, 1)):
                fu = f"{core}.instQueues.fuPool.{op}"
                self.ini += (f"[{fu}]\ncount=1\n[{fu}.opList]\nopClass={op}\n"
                             f"opLat={lat}\nissueLat={issue}\npipelined=true\n")
            self.stats[core+".numCycles"] = 150000
            self.stats[core+".commitStats0.committedInstType::MatrixOP"] = 5120 if i < 8 else 0
        for i, dram in enumerate(audit.DRAMS):
            self.ini += (f"[{dram}]\ntype=DRAMInterface\nrange=0:4294967296:{i}:64:128\n"
                         "pim_rank_stagger=false\npim_dual_row_buffer=false\npim_host_turn_window=0\n"
                         "enable_ddr_dimm_pim=true\naddr_mapping=RoRaBaCoCh\npim_granularity=rank\n"
                         "device_size=134217728\ndevice_rowbuffer_size=1024\npage_policy=open_adaptive\n"
                         "pim_sync_reduce_lat=120000\npim_quantum_divisor=8\n")
            self.ini += "".join(f"{k}={v}\n" for k, v in audit.DDR.items())
            values = dict(pimOpsSubmitted=600, pimChunksCompleted=600, pimQuantaCompleted=750,
                          pimRefreshCount=46, pimRefreshDeadlineMisses=0, pimMaxQuantumTicks=129000,
                          hostPktsBlockedByPim=12, pimRowConflictsCaused=21, pimBusyTicks=50000000,
                          pimWaitHostTicks=6000, pimMacOps=7*(2*163840+256*39), pimMatrixBytes=7*(327680+512*39))
            values.update({"bytesRead::total": 1048576, "bytesWritten::total": 65536})
            self.stats.update({dram+"."+k: v for k, v in values.items()})
        self.ini += (f"[{audit.DOOR}]\ntype=AcePimDoorbell\ndrams={' '.join(audit.DRAMS)}\n"
                     "pio_addr=4294967296\npim_window_base=2952790016\npim_window_bytes=1342177280\n"
                     "pio_latency=20000\npim_detail=true\npim_cacheable_io=true\npim_clwb_lat_per_line=4000\n"
                     "pim_kv_fence=20000\npim_reduction_lanes=16\npim_reduction_stage=1000\n")
        ctr = dict.fromkeys(audit.DETAIL, 0)
        ctr.update(pimRankJobs=2400, pimDetailedCommands=644, pimKvPublications=56, pimKvVisibleBytes=28672,
                   pimKvVisibilityTicks=2912000, pimBurstBytes=28*(327680+512*40))
        ring = dict.fromkeys(audit.RING, 0)
        ring.update(pimRingCommands=644, pimMultiVecOps=196, pimCoherenceTicks=30464000, pimActiveWindowTicks=40000000,
                    pimTrueOverlapTicks=30000000, pimPrefillOverlapTicks=20000000)
        self.stats.update({audit.DOOR+"."+k: v for k, v in {**ctr, **ring}.items()})
        self.raw = dict(guest_args=args.split(), placement="shared_ddr", dram="ddr5_4ch", num_cores=9,
                        cpu_only=False, addressed_pim=True, pim_detail=True, private_l2=True,
                        pim_cacheable_io=True, wide_mmio=True, wide_pim=True, mem_bytes=4<<30,
                        pim_window_bytes=1280<<20, pim_window_pa=2952790016, pim_window_va=0x1000000000,
                        doorbell_pa=4<<30, doorbell_va=0x2000000000, weight_alias_va=0x3000000000,
                        pim_quantum_divisor=8, detail_parameters=dict(pim_detail=True, pim_reduction_lanes=16,
                            pim_reduction_stage="1ns", pim_kv_fence="20ns"), detail_counters=ctr,
                        ring_counters=ring, roi_us=90, roi_begin_tick=1000000, roi_end_tick=91000000,
                        roi_metrics=dict(per_core_cycles=[150000]*9, num_cycles=150000,
                            dram_read_bytes_per_ch=[1048576]*4, dram_write_bytes_per_ch=[65536]*4,
                            dram_read_bytes_total=4194304, dram_write_bytes_total=262144,
                            pim_ops_submitted=2400, pim_chunks_completed=2400, host_pkts_blocked_by_pim=48,
                            pim_row_conflicts_caused=84, pim_busy_ticks=200000000, pim_wait_host_ticks=24000))

    def run_check(self, arm="aware", extra=""):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"config.ini").write_text(self.ini)
            (path/"guest.bin").write_text("ACE_TP_JSON "+json.dumps(self.guest))
            (path/"summary.json").write_text(json.dumps(self.raw))
            (path/"stats.txt").write_text("---------- Begin Simulation Statistics ----------\n"
                + "".join(f"{k} {v}\n" for k, v in self.stats.items()) + extra
                + "---------- End Simulation Statistics ----------\n")
            return audit.verify(path, self.case, arm, self.cfg, 1280<<20, 4)

    def test_unequal_depth_mha(self):
        result = self.run_check()
        self.assertEqual(result["matrix_ops"], 40960)
        self.assertEqual(result["macs"], 9454592)
        self.assertEqual(result["pim_burst_bytes"]-result["matrix_bytes"], 28*512)
        self.assertEqual(result["overlap_us"], 20)

    def test_gqa_and_isolated_arms(self):
        cfg = dict(QWEN7B_2L_CFG, num_hidden_layers=28)
        c = dict(self.case, input_kv=[1225, 1225], valid=13, padded_m=16)
        for arm in audit.MODES:
            work = audit._work(c, arm, cfg)
            self.assertEqual(work["matrix_ops"], 0 if arm == "decode" else 4*16*233046016//512)
            self.assertEqual(work["macs"], 0 if arm == "prefill" else 56*(233046016+7168*1226))
            self.assertEqual(work["matrix_bytes"], work["pim_burst_bytes"])
            if arm != "decode":
                ops = work["per_core_matrix_ops"]
                self.assertEqual(ops[0]-ops[4], 16*3584*(7168+1024)//512)

    def test_reject_corruption(self):
        for mapping, changes in (
            (self.guest, dict(input_kv=[21, 16], p_begin=0, p_count=28, d_count=2, padded_m=17,
                              valid=32, sink=.25, commands=645, gate_enabled=True, prefill_ovlp_ticks=0,
                              gate_wait_us=60, decode_us=float("nan"), qkv_us=42)),
            (self.raw, dict(roi_us=91, pim_quantum_divisor=2, cpu_only=True)),
            (self.raw["roi_metrics"], dict(pim_ops_submitted=42, dram_read_bytes_per_ch=[0]*4)),
            (self.stats, {"finalTick": 99000000, audit.CORES[4]+".commitStats0.committedInstType::MatrixOP": 0,
                          **{audit.DRAMS[0]+"."+k: n for k, n in dict(pimMacOps=1, pimMatrixBytes=2,
                              pimChunksCompleted=50, pimRefreshCount=4, pimRefreshDeadlineMisses=1).items()}})):
            for k, value in changes.items():
                with self.subTest(field=k):
                    old, mapping[k] = mapping[k], value
                    with self.assertRaises(ValueError):
                        self.run_check()
                    mapping[k] = old
        for extra in ("simTicks 90000000\n", "---------- Begin Simulation Statistics ----------\n"):
            with self.assertRaises(ValueError):
                self.run_check(extra=extra)
        with self.assertRaises(ValueError):
            self.run_check(arm="basic")
        self.ini = self.ini.replace("pim_rank_stagger=false", "pim_rank_stagger=true")
        with self.assertRaises(ValueError):
            self.run_check()

    def test_reject_matching_but_wrong_burst_totals(self):
        self.raw["detail_counters"]["pimBurstBytes"] += 28*512
        self.stats[audit.DOOR+".pimBurstBytes"] += 28*512
        with self.assertRaisesRegex(ValueError, "PIM MACs"):
            self.run_check()

    def test_reject_issue_rate_drift_or_stale_coherence(self):
        ini = self.ini
        self.ini = ini.replace("issueLat=2", "issueLat=1", 1)
        with self.assertRaisesRegex(ValueError, "ACE timing"):
            self.run_check()
        self.ini = ini
        self.raw["ring_counters"]["pimCoherenceTicks"] -= 4000
        self.stats[audit.DOOR+".pimCoherenceTicks"] -= 4000
        with self.assertRaisesRegex(ValueError, "PIM MACs"):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
