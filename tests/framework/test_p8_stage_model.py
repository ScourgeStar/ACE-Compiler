"""Portable unit tests for the P8.1-P2 stage-level event-driven joint performance model."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/placement"))
import p8_stage_model as sm


def _sample_profile(**overrides) -> sm.LayerStageProfile:
    base = dict(
        norm_us=105.0,
        qkv_us=1760.0,
        attn_o_us=3070.0,
        reduce_o_us=385.0,
        ffn_us=12670.0,
        reduce_down_us=305.0,
        decode_layer_us=1614.0,
        pim_active_frac=0.785,
        kv_workset_bytes=512 * 1024,
        p_layers=4,
        d_layers=28,
        valid_rows=64,
        pos_offset=448,
        batch_size=2,
        kv_sum=2562,
        gate_eligible=True,
    )
    base.update(overrides)
    return sm.LayerStageProfile(**base)


class StageModelPhysicsTests(unittest.TestCase):
    def test_serial_equals_standalone_sum_and_cross_beats_serial(self):
        prof = _sample_profile()
        ser = sm.simulate_epoch(prof, "serial")
        bas = sm.simulate_epoch(prof, "basic")
        aw = sm.simulate_epoch(prof, "dynamic_v2")
        self.assertAlmostEqual(ser["roi_us"], ser["prefill_us"] + ser["decode_us"], places=6)
        self.assertGreaterEqual(bas["roi_us"], max(ser["prefill_us"], ser["decode_us"]))
        self.assertLess(bas["roi_us"], ser["roi_us"])
        self.assertLess(aw["roi_us"], ser["roi_us"])
        self.assertGreaterEqual(aw["gate_wait_us"], 0.0)

    def test_monotonicity_with_rank_blocking_contention(self):
        prof = _sample_profile()
        low = sm.simulate_epoch(prof, "basic", sm.ModelHardwareParams(beta_p_rank=0.40))
        high = sm.simulate_epoch(prof, "basic", sm.ModelHardwareParams(beta_p_rank=0.85))
        self.assertGreater(high["prefill_us"], low["prefill_us"])
        self.assertGreater(high["roi_us"], low["roi_us"])

    def test_gate_ineligible_and_decode_dominated_edge_cases(self):
        # Gate ineligible -> aware identical to basic with zero gate wait.
        no_gate = _sample_profile(gate_eligible=False)
        b0 = sm.simulate_epoch(no_gate, "basic")
        a0 = sm.simulate_epoch(no_gate, "dynamic_v2")
        self.assertAlmostEqual(b0["roi_us"], a0["roi_us"], places=6)
        self.assertEqual(a0["gate_wait_us"], 0.0)
        rec0 = sm.recommend_p8_schedule(no_gate)
        self.assertEqual(rec0["selected_policy"], "basic")

        # Decode-dominated -> dynamic controller releases immediately (zero hold).
        dec_dom = _sample_profile(p_layers=1, d_layers=28, decode_layer_us=2500.0)
        a1 = sm.simulate_epoch(dec_dom, "dynamic_v2")
        self.assertEqual(a1["gate_wait_us"], 0.0)
        rec1 = sm.recommend_p8_schedule(dec_dom)
        self.assertEqual(rec1["selected_policy"], "basic")

    def test_zero_shot_stage_a_accuracy_beats_legacy_by_order_of_magnitude(self):
        opt_archive = ROOT / "experiments/placement/p8_opt_7b_stage_a_final.json"
        if not opt_archive.is_file():
            self.skipTest("Stage A final archive missing")
        res = sm.evaluate_archive(opt_archive, "dynamic_v1")
        # Legacy p8_predictions.json had 12.770 ms MAE on 4P28D delta;
        # stage-level model (calibrated strictly on frozen p8b 2P2D) must be < 1.5 ms!
        self.assertLess(res["summary"]["delta_mae_ms"], 1.5)
        self.assertLess(res["summary"]["delta_mae_4p28d_ms"], 1.5)
        self.assertLess(res["summary"]["basic_mae_ms"], 2.0)


if __name__ == "__main__":
    unittest.main()
