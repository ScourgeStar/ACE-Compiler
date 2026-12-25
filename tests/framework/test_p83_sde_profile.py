"""Functional fixed-gate compiler replay. Direct guest CLI, no gem5 or latency claims."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, read, write
from ace_compiler.replay import replay, _audit, _decode


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" and os.getenv("ACE_SDE"),
                     "requires the x86 ACE toolchain and SDE")
class ProfileReplay(unittest.TestCase):
    def test_shrinking_slice_and_gqa_tail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
            cfg.update(model_name="P83-GQA-SDE", hidden_size=256, num_attention_heads=8,
                       num_key_value_heads=4, head_dim=32, intermediate_size=512,
                       max_position_embeddings=256, num_hidden_layers=8)
            write(root/"config.json", cfg)
            bundle = root/"bundle"
            build(root/"config.json", None, bundle, placement="shared", fast_runtime=True,
                  tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8)
            plan = read(bundle/"plan.json")
            self.assertTrue(plan["stage_profile"]["mlir_verified"])
            for mixed in (False, True):
                out = root / ("mixed" if mixed else "solo")
                rows = [dict(id=1, prompt=[2,3], arrival_ns=0, max_new_tokens=12 if mixed else 1)]
                if mixed:
                    rows.append(dict(id=2, prompt=[j%64 for j in range(137)], arrival_ns=0,
                                     max_new_tokens=2))
                write(root/"requests.json", rows)
                ref = replay(bundle, root/"requests.json", out, engine="sde", slots=len(rows),
                             policy="cross", prefill_threads=8, decode_thread=True,
                             prefill_slice_layers=4, pim_phase_aware=True)
                result = out/"compiler.bin"
                # Use the same wire inputs. SDE wall times are not performance measurements.
                cmd = [os.environ["ACE_SDE"], "-future-ag", "--", bundle/"ace-sde",
                       "--scheduler-policy", "compiler-profile", "--prefill-slice-layers", "4",
                       "--tpot-slo-ns", "106000000", "--prefill-threads", "8", "--decode-thread",
                       "--pim-phase-aware", "--replay", bundle/"weights.bin",
                       out/"sde-cross/batch.bin", result]
                text = subprocess.check_output(cmd, text=True)
                stats = {}
                for tag in ("ACE_RUN_JSON ", "ACE_PHASE_JSON "):
                    line, = [x for x in text.splitlines() if x.startswith(tag)]
                    stats.update(json.loads(line[len(tag):]))
                layout = dict(ref["memory"], tpot_slo_ns=106000000)
                inputs = read(out/"requests.json")
                outputs, events = _decode(result, inputs, stats, layout, cfg, None)
                _audit(inputs, outputs, events, stats, plan, layout, 0, False)
                self.assertEqual([r["token_ids"] for r in outputs],
                                 [r["token_ids"] for r in ref["requests"]])
                widths = [e["layer_end"] - e["layer_begin"] for e in events if e["prefill"]]
                self.assertEqual(widths[:4], [2]*4)
                self.assertTrue(all(k in (2,4,8) for k in widths))
                self.assertEqual(bool(stats["pim_gate_windows"]), mixed)
                print("SDE", "mixed" if mixed else "solo", "widths", widths,
                      "eligible gate windows", stats["pim_gate_windows"], "token IDs matched")


if __name__ == "__main__":
    unittest.main()
