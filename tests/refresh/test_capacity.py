"""Small positive, negative and boundary tests for BF16 residency."""

import json
import unittest

if __package__:
    from .capacity import QWEN_MODEL, check_capacity
else:
    from capacity import QWEN_MODEL, check_capacity


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.model = json.loads(QWEN_MODEL.read_text())
        self.shape = dict(batch=64, context_tokens=16384, generated_tokens=0,
                          resident_layers=1, budget_bytes=3 * 2**30, channels=4,
                          pim_channels=4, execution="shape_only")

    def estimate(self, **overrides):
        return check_capacity(self.model, **(self.shape | overrides))

    def test_shared_qwen_snapshot(self):
        r = self.estimate()
        self.assertEqual(r["projection_bf16_bytes"], 466_092_032)
        self.assertEqual(r["resident_kv_bytes"], 2_147_483_648)
        self.assertEqual(r["pim_minimum_bytes"], 2_613_575_680)
        self.assertEqual(r["additional_host_weight_bytes"], 0)
        self.assertTrue(r["lower_bound_fits"])
        self.assertFalse(r["actual_residency_verified"])

    def test_isolated_overflow_tolerated_only_for_shapes(self):
        r = self.estimate(pim_channels=2)
        self.assertEqual(r["pim_budget_bytes"], 1_610_612_736)
        self.assertEqual(r["pim_shortfall_bytes"], 1_002_962_944)
        self.assertEqual(r["host_shortfall_bytes"], 0)
        self.assertFalse(r["lower_bound_fits"])
        with self.assertRaises(MemoryError):
            self.estimate(pim_channels=2, execution="executable")

    def test_isolated_host_must_accommodate_its_own_copy(self):
        r = self.estimate(batch=1, context_tokens=1, pim_channels=3,
                          budget_bytes=2**30)
        self.assertEqual(r["pim_shortfall_bytes"], 0)
        self.assertGreater(r["host_shortfall_bytes"], 0)
        with self.assertRaises(MemoryError):
            self.estimate(batch=1, context_tokens=1, pim_channels=3,
                          budget_bytes=2**30, execution="executable")

    def test_generation_and_exact_boundary(self):
        limit = 2_613_575_680
        r = self.estimate(budget_bytes=limit, execution="executable")
        self.assertTrue(r["lower_bound_fits"])
        self.assertFalse(r["actual_residency_verified"])
        self.assertEqual(r["kv_per_step_bytes"], 131_072)
        with self.assertRaises(MemoryError):
            self.estimate(budget_bytes=limit - 1, execution="executable")
        with self.assertRaises(MemoryError):
            self.estimate(budget_bytes=limit, execution="executable",
                          generated_tokens=1)
        self.assertEqual(self.estimate(generated_tokens=128)["pim_minimum_bytes"],
                         2_630_352_896)

    def test_full_model_and_smaller_batch(self):
        self.assertEqual(self.estimate(resident_layers=28)["pim_minimum_bytes"],
                         73_180_119_040)
        r = self.estimate(batch=32, context_tokens=16384, generated_tokens=128,
                          pim_channels=2, execution="executable")
        self.assertTrue(r["lower_bound_fits"])
        self.assertEqual(r["resident_kv_bytes"], 1_082_130_432)

    def test_invalid_input_is_not_an_intentional_shape_run(self):
        for invalid in (dict(generated_tokens=-1), dict(context_tokens=0),
                        dict(pim_channels=5), dict(resident_layers=29),
                        dict(batch=1.5), dict(budget_bytes=0),
                        dict(execution="unknown")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.estimate(**invalid)
        self.model["num_local_experts"] = 8
        with self.assertRaises(ValueError):
            self.estimate()


if __name__ == "__main__":
    unittest.main()
