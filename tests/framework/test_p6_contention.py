"""Tests for gem5 Patch 0018: opt-in shared-DDR ACE vs PIM contention control & multicore overlap fix."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import GEM5, build, check_mapping, read, run, write

TEST_CFG = {
    "model_type": "qwen2",
    "model_name": "qwen-p018-test",
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "vocab_size": 64,
    "max_position_embeddings": 128,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "qkv_bias": True,
}


TEST_REQUESTS = [
    {"id": 1, "arrival_epoch": 0, "prompt": [i % 64 for i in range(64)], "max_new_tokens": 4},
    {"id": 2, "arrival_epoch": 0, "prompt": [(i + 5) % 64 for i in range(64)], "max_new_tokens": 4},
    {"id": 3, "arrival_epoch": 1, "prompt": [(i + 11) % 64 for i in range(64)], "max_new_tokens": 3},
]


class Patch0018Tests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ACE_TEST_PATCH_0018"), "set ACE_TEST_PATCH_0018=1 to run gem5 O3 checks")
    def test_contention_control_zero_ulp_and_multicore_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_p = root / "cfg.json"
            req_p = root / "req.json"
            write(cfg_p, TEST_CFG)
            write(req_p, TEST_REQUESTS)
            bundle = root / "bundle"
            build(cfg_p, None, bundle, placement="shared", fast_runtime=True, tail_tiles=True,
                  tensor_parallel=4)
            base = run(bundle, req_p, root / "legacy", slots=3, decode_batch=2, policy="cross",
                       engine="gem5", verify=True, prefill_threads=4, decode_thread=True,
                       num_cores=5, private_l2=True, pim_detail=True, pim_quantum_divisor=8,
                       pim_cacheable_io=True, simulator=GEM5, stable_argv=True)
            opt = run(bundle, req_p, root / "p018", slots=3, decode_batch=2, policy="cross",
                      engine="gem5", verify=True, prefill_threads=4, decode_thread=True,
                      num_cores=5, private_l2=True, pim_detail=True, pim_quantum_divisor=8,
                      pim_cacheable_io=True, pim_host_turn_ns=200.0, pim_rank_stagger=True,
                      simulator=GEM5, stable_argv=True)
            # Bit-for-bit numerical identity & zero refresh misses
            self.assertTrue(base["verified"] and opt["verified"])
            self.assertEqual(base["output_sha256"], opt["output_sha256"])
            for rep in (base, opt):
                for ch in rep["device"]["channels"]:
                    self.assertEqual(ch["RefreshDeadlineMisses"], 0)
                rc = rep["device"]["ring_counters"]
                self.assertGreater(rc["pimPrefillOverlapTicks"], 0)
                self.assertLessEqual(rc["pimPrefillOverlapTicks"], rc["pimTrueOverlapTicks"])
                self.assertLessEqual(rc["pimTrueOverlapTicks"], rc["pimActiveWindowTicks"])
            # Multicore overlap fix: true Prefill x PIM overlap must be substantial (>20% of active window)
            rc_opt = opt["device"]["ring_counters"]
            self.assertGreater(rc_opt["pimPrefillOverlapTicks"] / rc_opt["pimActiveWindowTicks"], 0.20)
            # Different directory lengths perturb the SE guest stack and the
            # controller state at ROI entry. Require the exact same workload.
            sum_base = read(root / "legacy/gem5-cross/gem5/summary.json")
            sum_opt = read(root / "p018/gem5-cross/gem5/summary.json")
            bm, om = sum_base["roi_metrics"], sum_opt["roi_metrics"]
            self.assertEqual(sum_base["guest_args"], sum_opt["guest_args"])
            self.assertEqual(sum_base["guest_args"][-3:], ["../../bundle/weights.bin", "batch.bin", "actual.bin"])
            self.assertEqual(sum_opt["pim_host_turn_ns"], 200.0)
            self.assertTrue(sum_opt["pim_rank_stagger"])
            self.assertGreater(om["pim_host_turns"], 0)
            self.assertEqual(bm["pim_rank_stagger_defers"], 0)
            self.assertEqual(base["device"]["pim_macs"], opt["device"]["pim_macs"])
            with self.assertRaisesRegex(ValueError, "arbitration mismatch"):
                check_mapping(root/"p018/gem5-cross/gem5", dict(sum_opt, pim_host_turn_ns=0),
                              dict(opt["memory"], pim_host_turn_ns=0))
            print(f"\n  [Patch0018 test] legacy: roi={sum_base['roi_us']:.1f}us blk={bm['host_pkts_blocked_by_pim']} "
                  f"rconf={bm['pim_row_conflicts_caused']} ovlp={base['device']['ring_counters']['pimPrefillOverlapTicks']/1e6:.1f}us",
                  flush=True)
            print(f"  [Patch0018 test] p018:   roi={sum_opt['roi_us']:.1f}us blk={om['host_pkts_blocked_by_pim']} "
                  f"rconf={om['pim_row_conflicts_caused']} ovlp={rc_opt['pimPrefillOverlapTicks']/1e6:.1f}us",
                  flush=True)
            stats_txt = (root / "p018/gem5-cross/gem5/stats.txt").read_text(errors="replace")
            self.assertIn("pimRankStaggerDefers", stats_txt)
            self.assertLessEqual(om["host_pkts_blocked_by_pim"], bm["host_pkts_blocked_by_pim"])


if __name__ == "__main__":
    unittest.main()
