"""Opt-in P8 check of the production K4 queue with a synthetic H128 model."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, digest, read, run, write
from ace_compiler.graph import execution_from_result


@unittest.skipUnless(os.getenv("ACE_TEST_P8_QUEUE") == "1", "requires ace-opt, SDE and NumPy")
class ProductionQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.bundle = cls.work / "bundle"
        cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
        if (cfg["hidden_size"], cfg["vocab_size"]) != (128, 64):
            raise ValueError("expected the small H128 grid fixture")
        cfg.update(model_name="P8-H128-28L-K4", num_hidden_layers=28, max_position_embeddings=256)
        write(cls.work / "config.json", cfg)
        build(cls.work / "config.json", None, cls.bundle, fast_runtime=True, placement="shared",
              tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8, pim_lm_head=True)

    def check_graph(self, graph, early, aware):
        epochs = graph["epochs"]
        self.assertEqual(len(epochs), 35)
        self.assertEqual([e["prefill"] for e in epochs], [1]*7 + [2]*7 + [3]*21)
        self.assertEqual([e["rows"] for e in epochs], [1]*7 + [2]*7 + [64]*14 + [17]*7)
        self.assertEqual([(e["layer_begin"], e["layer_end"]) for e in epochs],
                         [(i, i+4) for i in range(0, 28, 4)]*5)

        # Lengths are per-request input positions before the next KV append.
        lengths = {1: 1, 2: 2, 3: 145}
        gated = []
        for i, e in enumerate(epochs):
            batch = e["decodes"]
            self.assertNotIn(e["prefill"], batch)
            self.assertEqual(batch, [] if i < 7 or i >= 29-early else [1] if i < 14 else [2, 1])
            windows = e.get("dispatch_windows", [])
            self.assertEqual(len(windows), int(bool(batch)))
            if i == 28:
                self.assertEqual(lengths, {1: 22, 2: 16, 3: 145})
                self.assertEqual([lengths[r] for r in batch], [] if early else [16, 22])
            if windows:
                self.assertTrue(e["dispatch_verified"])
                self.assertEqual(windows[0]["prefill"], [e["layer_begin"], e["layer_end"]])
                self.assertEqual(windows[0]["decode"], [0, 28])
                if windows[0]["pim_gate"]:
                    gated.append(i)
            for rid in batch:
                lengths[rid] += 1
        self.assertEqual(gated, [28] if aware and not early else [])

        # Each request publishes all layers at its last prompt slice, before
        # any Decode of that request. Neither a chunk nor a slice can sample.
        for rid, final_epoch in ((1, 6), (2, 13), (3, 34)):
            nodes = [n for n in graph["nodes"] if n["request"] == rid]
            visible = [n for n in nodes if n["op"] == "P_VISIBLE"]
            self.assertEqual([(n["layer"], n["epoch"]) for n in visible],
                             [(l, final_epoch) for l in range(28)])
            samples = [n["epoch"] for n in nodes if n["op"] == "SAMPLE"]
            self.assertEqual(samples, [final_epoch] + [i for i, e in enumerate(epochs) if rid in e["decodes"]])
        return lengths

    def check_workload(self, early):
        # Each decoder consumes its last KV row at epoch 28, or at 27 if
        # shortened by one token. Epoch 28 first reaches the 128-row gate.
        work = self.work / ("retired" if early else "paired")
        work.mkdir()
        requests = [dict(id=rid, prompt=[(rid+i) % 64 for i in range(n)], max_new_tokens=cap)
                    for rid, n, cap in ((1, 1, 23-early), (2, 2, 16-early), (3, 145, 1))]
        write(work / "requests.json", requests)
        hashes = set()
        for aware in (False, True):
            out = work / ("aware" if aware else "basic")
            report = run(self.bundle, work / "requests.json", out, engine="sde", verify=True,
                         policy="cross", slots=3, decode_batch=2, prefill_slice_layers=4,
                         prefill_threads=8, decode_thread=True, pim_phase_aware=aware)
            self.assertTrue(report["verified"])
            # verify=True runs the matched serial SDE arm as well as NumPy.
            self.assertEqual(report["checks"], ["sde-cross", "sde-serial"])
            hashes.update(digest(out / mode / "actual.bin") for mode in report["checks"])
            hashes.add(report["output_sha256"])
            ex = report["execution"]
            self.assertEqual((ex["paired_steps"], ex["decode_steps"]), (22-early, 37-2*early))
            self.assertEqual(ex["commands"], 11980 if early else 12625)
            self.assertEqual(ex["pim_gate_windows"], int(aware and not early))
            graph = execution_from_result(self.bundle, out / "result.json")
            lengths = self.check_graph(graph, early, aware)
            oracle = read(out / "oracle.json")
            self.assertTrue(oracle["passed"] and oracle["greedy_match"])
            self.assertEqual((oracle["tensor_parallel"], oracle["ffn_tensor_parallel"]), (4, 8))
            self.assertLess(max(oracle["max_abs_logits"], oracle["max_abs_kv"]), 1e-2)
            for req, actual, ref in zip(requests, report["requests"], oracle["requests"], strict=True):
                rid = req["id"]
                self.assertEqual((actual["id"], ref["request_id"]), (rid, rid))
                self.assertEqual(len(actual["token_ids"]), req["max_new_tokens"])
                self.assertEqual(actual["token_ids"], ref["token_ids"])
                self.assertEqual((actual["valid_kv"], ref["valid_kv"]), (lengths[rid], lengths[rid]))
                self.assertEqual(ref["kv_checked"], 28 * 2 * lengths[rid] * 128)
                self.assertEqual(ref["logits_checked"], req["max_new_tokens"] * 64)
        self.assertEqual(len(hashes), 1, "serial, basic and aware captures differ")

    def test_one_paired_tail_slice(self):
        self.check_workload(early=False)

    def test_both_decoders_retire_before_the_gate(self):
        self.check_workload(early=True)


if __name__ == "__main__":
    unittest.main()
