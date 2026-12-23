"""Check the actual PIM vocabulary projection and multiple independent Decode groups."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import (build, open_bundle, read, ring_command_count,
                                    run, write)
from ace_compiler.graph import execution_from_result, expand_execution
from ace_compiler.replay import replay
from ace_compiler.service import Session

MODEL = read(ROOT/"experiments/placement/p6_grid_config.json")
INPUTS = [dict(id=30+i, prompt=[i, 31, 32, 700+i, 2047-i], max_new_tokens=n)
          for i, n in enumerate((5, 4, 3, 1))]
OPTS = dict(placement="shared", fast_runtime=True, pim_lm_head=True)
COMMON = dict(slots=4, decode_thread=True, decode_batch=3)


def tokens(report):
    return [r["token_ids"] for r in report["requests"]]


class RingAccounting(unittest.TestCase):
    def test_group_limit_is_not_a_cap_on_active_requests(self):
        plan = dict(layers=2, decode_program=[[2, 0, 0, i] for i in range(4)])
        layout = dict(decode_batch=100)
        self.assertEqual(ring_command_count(plan, layout, [list(range(100))], 0), 2*(7+800))
        plan.update(decode_micro_batch=2, lm_head={"engine": "PIM"})
        layout.update(decode_thread=True, decode_micro_batch=2, pim_lm_head=True)
        self.assertEqual(ring_command_count(plan, layout, [[], [1, 2, 3], [2]], 2),
                         2*(3*7+4*8)+2+2)
        for change in (dict(decode_thread=False), dict(decode_micro_batch=True),
                       dict(decode_micro_batch=1), dict(pim_lm_head=False)):
            with self.assertRaises(ValueError):
                ring_command_count(plan, dict(layout, **change), [[1]], 1)

    def test_invalid_build_options(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            write(p/"cfg", MODEL)
            for kw in (dict(placement="cpu"), dict(fast_runtime=False), dict(pim_lm_head=1),
                       dict(decode_micro_batch=True), dict(decode_micro_batch=65)):
                with self.assertRaisesRegex(ValueError, "lm_head|micro-batch"):
                    build(p/"cfg", None, p/"unused", **dict(OPTS, **kw))
            write(p/"cfg", dict(MODEL, vocab_size=33))
            with self.assertRaisesRegex(ValueError, "lm_head"):
                build(p/"cfg", None, p/"unused", **OPTS)


@unittest.skipUnless(os.getenv("ACE_TEST_P6_RUNTIME") == "1", "requires compiler, SDE and O3")
class RuntimeIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.b = self.p/"bundle"
        write(self.p/"batch", INPUTS)
        write(self.p/"trace", [dict(r, arrival_ns=0) for r in INPUTS])

    def test_hybrid_untied_micro_batch_and_full_capture(self):
        p, b = self.p, self.b
        write(p/"cfg", dict(MODEL, vocab_size=2048, tie_word_embeddings=False))
        build(p/"cfg", None, b, tensor_parallel=4, ffn_tensor_parallel=8, tail_tiles=True,
              decode_micro_batch=2, **OPTS)
        _, plan, meta = open_bundle(b)
        with self.assertRaisesRegex(ValueError, "dedicated worker"):
            run(b, p/"batch", p/"invalid", prefill_threads=8)
        opts = dict(COMMON, prefill_threads=8)
        for invalid in (dict(pim_host_turn_ns=-1), dict(pim_rank_stagger=True, pim_dual_row_buffer=True)):
            with self.assertRaises(ValueError):
                run(b, p/"batch", p/"invalid", **opts, **invalid)
        for invalid in (dict(slice_coarse=1), dict(tpot_slo_ns=-1), dict(ttft_slo_ns=1000),
                        dict(tpot_slo_ns=100, prefill_slice_layers=2, slice_coarse=1)):
            with self.assertRaises(ValueError):
                replay(b, p/"trace", p/"invalid", engine="sde", **opts, **invalid)
        result = run(b, p/"batch", p/"run", engine="gem5", verify=True,
                     pim_detail=True, pim_cacheable_io=True, private_l2=True,
                     num_cores=9, pim_quantum_divisor=8, **opts)
        self.assertTrue(result["verified"])
        self.assertEqual(result["checks"], ["sde-cross", "sde-serial", "gem5-cross"])
        self.assertEqual(result["memory"]["lm_head_extra_y_bytes"], (2048-512)*3*4)
        self.assertEqual(result["memory"]["lm_head_bytes"], 2*128*2048)
        self.assertEqual(result["execution"]["decode_steps"], 9)
        self.assertEqual(result["device"]["detail_counters"]["pimDetailedCommands"],
                         result["execution"]["commands"])
        replay(b, p/"trace", p/"replay", engine="sde", **opts)
        with Session(b, p/"serve", engine="sde", **opts) as session:
            session.submit(INPUTS)
            session.drain()
            session.run()
        for directory in ("run", "serve", "replay"):
            file = p/directory/"result.json"
            self.assertEqual(tokens(read(file)), tokens(result))
            graph = execution_from_result(b, file)
            heads = [n for n in graph["nodes"] if n["op"] == "LM_HEAD"]
            self.assertEqual(len(heads), 13)
            self.assertTrue(all(n["engine"] == "PIM" for n in heads))
            self.assertTrue(any(e["prefill"] and [len(g) for g in e["decode_micro_batches"]] == [2, 1]
                                for e in graph["epochs"]))
        for change in (dict(ffn_tensor_parallel=4), dict(decode_micro_batch=1)):
            bad = dict(result, memory=dict(result["memory"], **change))
            with self.assertRaises(ValueError):
                expand_execution(plan, read(p/"run/requests.json"), bad)
        for change in (dict(decode_micro_batch=True), dict(pim_lm_head=1)):
            write(b/"manifest.json", dict(meta, **change))
            with self.assertRaises(ValueError):
                open_bundle(b)

    def test_tied_panel_reuses_embedding(self):
        p, b = self.p, self.b
        write(p/"cfg", dict(MODEL, vocab_size=2048))
        build(p/"cfg", None, b, decode_micro_batch=1, **OPTS)
        for engine in ("host", "sde"):
            report = run(b, p/"batch", p/engine, engine=engine, verify=True, **COMMON)
            self.assertTrue(report["verified"])
        self.assertEqual(tokens(read(p/"host/result.json")), tokens(report))
        build(p/"cfg", None, p/"cpu-head", fast_runtime=True, placement="shared")
        cpu = run(p/"cpu-head", p/"batch", p/"cpu", engine="sde", verify=True, **COMMON)
        # The CPU head reduces SIMD lanes in a tree. PIM accumulates in K order.
        # Check every logit, all cached KV words and all greedy choices.
        import numpy as np
        sys.path.insert(0, str(ROOT/"experiments/placement"))
        from p5_quality_sde import read_captures
        self.assertEqual(tokens(cpu), tokens(report))
        left, right = (read_captures(p/d/"sde-cross/actual.bin", read(p/d/"requests.json"), read(p/"cfg"))
                       for d in ("cpu", "sde"))
        for rid in left:
            np.testing.assert_array_equal(left[rid][2], right[rid][2])
            np.testing.assert_allclose(left[rid][1], right[rid][1], rtol=0, atol=1e-5)
        self.assertEqual(cpu["memory"]["host_estimate_bytes"]-report["memory"]["host_estimate_bytes"],
                         2*128*2048)


if __name__ == "__main__":
    unittest.main()
