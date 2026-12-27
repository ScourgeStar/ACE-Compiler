"""P3 multi-core Private-L2 ACE+PIM correctness tests (SDE + gem5.fast + NumPy).

Verifies bit-exact output equality across:
  1) 1-core baseline vs 2-core Private-L2 Core Specialization (1P+1D) on Shared 4ch
  2) 2-core (2P) and 4-core (4P) M-row ACE Prefill scaling on M=64 + tail M=32/16 prompts
  3) 5-core (4P+1D) Private-L2 on Half-Depth Grouped G=L/2, skew=L/2 (1.0x weight)
     including replay() + roi.measure() + economics.evaluate() integration.
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "placement"))
from ace_compiler.framework import GEM5, build, read, run, write
from ace_compiler.replay import replay
import economics


def _cfg_4l():
    return {
        "model_type": "qwen2",
        "model_name": "p3-mt-4l",
        "hidden_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "vocab_size": 256,
        "max_position_embeddings": 256,
        "tie_word_embeddings": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "qkv_bias": True,
    }


def _reqs():
    return [
        {"id": 1, "prompt": [(11 * i + 3) % 256 for i in range(64)], "max_new_tokens": 4, "arrival_epoch": 0},
        {"id": 2, "prompt": [(13 * i + 7) % 256 for i in range(50)], "max_new_tokens": 3, "arrival_epoch": 0},
        {"id": 3, "prompt": [(17 * i + 5) % 256 for i in range(32)], "max_new_tokens": 3, "arrival_epoch": 0},
        {"id": 4, "prompt": [(19 * i + 9) % 256 for i in range(16)], "max_new_tokens": 2, "arrival_epoch": 0},
    ]


@unittest.skipUnless(os.getenv("ACE_TEST_GEM5") == "1", "requires SDE and gem5")
class TestP3MultiCore(unittest.TestCase):
    def test_1_shared_1p1d_and_4p_bit_exact_gem5(self):
        with tempfile.TemporaryDirectory(prefix="ace-p3-mt1-") as td:
            d = Path(td)
            cfg_p = d / "cfg.json"
            req_p = d / "req.json"
            write(cfg_p, _cfg_4l())
            write(req_p, _reqs())
            b = d / "bundle_shared"
            build(cfg_p, None, b, placement="shared", fast_runtime=True, tail_tiles=True)

            # 1-core reference + NumPy Oracle
            r1 = run(b, req_p, d / "r1c", engine="gem5", policy="cross", slots=4,
                     decode_batch=2, verify=True, pim_detail=True, pim_quantum_divisor=8,
                     pim_cacheable_io=True, simulator=GEM5)
            self.assertTrue(r1["verified"])

            # 2-core Private-L2 (1P + 1D) must match 1-core bit-exact!
            r2 = run(b, req_p, d / "r2c_1p1d", engine="gem5", policy="cross", slots=4,
                     decode_batch=2, verify=False, pim_detail=True, pim_quantum_divisor=8,
                     pim_cacheable_io=True, num_cores=2, private_l2=True,
                     prefill_threads=1, decode_thread=True, simulator=GEM5)
            self.assertEqual(r1["requests"], r2["requests"])
            self.assertGreater(r2["execution"]["paired_in_flight_ticks"], 0)
            s2 = read(d / "r2c_1p1d/gem5-cross/gem5/summary.json")
            self.assertTrue(s2["private_l2"])
            self.assertEqual(len(s2["roi_metrics"]["per_core_cycles"]), 2)

            # 4-core Private-L2 M-row Prefill scaling (4P) must match 1-core bit-exact!
            r4 = run(b, req_p, d / "r4c_4p", engine="gem5", policy="cross", slots=4,
                     decode_batch=2, verify=False, pim_detail=True, pim_quantum_divisor=8,
                     pim_cacheable_io=True, num_cores=4, private_l2=True,
                     prefill_threads=4, decode_thread=False, simulator=GEM5)
            self.assertEqual(r1["requests"], r4["requests"])
            self.assertEqual(r1["device"]["matrix_ops"], r4["device"]["matrix_ops"])
            s4 = read(d / "r4c_4p/gem5-cross/gem5/summary.json")
            self.assertEqual(len(s4["roi_metrics"]["per_core_cycles"]), 4)

    def test_2_half_depth_5c_4p1d_replay_and_economics(self):
        with tempfile.TemporaryDirectory(prefix="ace-p3-mt2-") as td:
            d = Path(td)
            cfg_p = d / "cfg.json"
            timed_p = d / "timed.json"
            write(cfg_p, _cfg_4l())
            reqs = [dict({k: v for k, v in r.items() if k != "arrival_epoch"}, arrival_ns=0)
                    for r in _reqs()]
            write(timed_p, reqs)
            b = d / "bundle_g2_half"
            build(cfg_p, None, b, placement="staggered", group_size="half", layer_skew=2,
                  fast_runtime=True, tail_tiles=True)

            # 1-core serial baseline replay
            rep1 = replay(b, timed_p, d / "rep1", engine="gem5", slots=4, decode_batch=2,
                          policy="serial", pim_detail=True, stable_argv=True,
                          pim_quantum_divisor=8, pim_cacheable_io=True, simulator=GEM5)
            # 5-core (4P + 1D) Private-L2 Half-Depth G=L/2 cross replay
            rep5 = replay(b, timed_p, d / "rep5", engine="gem5", slots=4, decode_batch=2,
                          policy="cross", pim_detail=True, stable_argv=True,
                          pim_quantum_divisor=8, pim_cacheable_io=True, num_cores=5,
                          private_l2=True, prefill_threads=4, decode_thread=True,
                          simulator=GEM5)
            t1 = [(r["id"], r["token_ids"]) for r in rep1["requests"]]
            t5 = [(r["id"], r["token_ids"]) for r in rep5["requests"]]
            self.assertEqual(t1, t5)
            self.assertGreater(rep5["execution"]["paired_in_flight_ticks"], 0)
            self.assertLess(rep5["execution"]["elapsed_ns"], rep1["execution"]["elapsed_ns"])

            # Verify economics.py + roi.measure() work seamlessly on 5-core Private-L2 replay!
            report, roi = economics.load_replay(d / "rep5/result.json")
            ev = economics.evaluate(
                report, ttft_ns=50_000_000, tpot_ns=5_000_000, roi=roi, pim_channels=4,
                prices={"cpu": 100, "dram_per_gib": 5, "pim_per_channel": 10},
                energy={"cpu_w": 35.0, "dram_w_per_gib": 0.3, "pim_w_per_channel": 1.5,
                        "dram_pj_per_byte": 24.0, "pim_burst_pj_per_byte": 4.0,
                        "pim_dq_pj_per_byte": 12.0, "pim_pj_per_mac": 0.5},
            )
            self.assertEqual(ev["good_requests"], 4)
            self.assertGreater(ev["estimated_energy_j"]["good_tokens_per_j"], 0)


if __name__ == "__main__":
    unittest.main()
