"""Compare grouped and default tensor kernels on the same nonzero SDE replay."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.framework import build, digest, read, write
from ace_compiler.replay import replay


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" and os.getenv("ACE_SDE"),
                     "requires x86 ACE toolchain and Intel SDE")
class PanelReplayTests(unittest.TestCase):
    def test_grouped_panels_preserve_tokens_and_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
            # Q and Gate/Up each have 128 output columns per shard.
            cfg.update(model_name="P85-GQA-Panels", hidden_size=512, intermediate_size=1024,
                       num_attention_heads=8, num_key_value_heads=4, head_dim=64,
                       num_hidden_layers=4, tie_word_embeddings=False)
            write(root / "config.json", cfg)
            write(root / "requests.json", [
                dict(id=1, prompt=[2, 3, 4], arrival_ns=0, max_new_tokens=5),
                dict(id=2, prompt=[i % 64 for i in range(67)], arrival_ns=0, max_new_tokens=2),
            ])

            def run_arm(name, **options):
                bundle = root / name
                build(root / "config.json", None, bundle, placement="shared", fast_runtime=True,
                      tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8, **options)
                report = replay(bundle, root / "requests.json", root / f"run_{name}",
                                engine="sde", policy="cross", slots=2, decode_batch=1,
                                prefill_threads=8, decode_thread=True, prefill_slice_layers=4,
                                tpot_slo_ns=106_000_000, ttft_slo_ns=320_000_000,
                                pim_phase_aware=False, scheduler_policy="compiler-profile")
                self.assertEqual(report["source"], "synthetic")
                tokens = [r["token_ids"] for r in report["requests"]]
                self.assertEqual([len(t) for t in tokens], [5, 2])
                ex = report["execution"]
                self.assertGreater(ex["paired_steps"], 0)
                self.assertGreater(ex["sched_decisions"], 0)
                self.assertEqual((ex["chunks"], ex["prefill_layers"], ex["decode_steps"]), (3, 12, 5))
                work = {key: ex[key] for key in ("commands", "publications", "plan_callbacks", "graph_events")}
                return digest(bundle / "weights.bin"), tokens, work

            baseline = run_arm("default")
            grouped = run_arm("grouped", tensor_group_panels=True)
            self.assertEqual(grouped, baseline)
            # A dropped build option would also produce identical tokens.
            self.assertTrue(any(digest(root / "default" / f"tensor_m{m}.o") !=
                                digest(root / "grouped" / f"tensor_m{m}.o") for m in (16, 32, 64)))


if __name__ == "__main__":
    unittest.main()
