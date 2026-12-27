"""Check the MLIR graph, its request expansion and the C runtime tracker."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.graph import expand_execution, expand_graph, read_graph
from ace_compiler.pipeline import compile_kernels
from ace_compiler.weights import normalize_config

ACE_OPT = Path(os.getenv("ACE_OPT", ROOT / "build/ace-framework/tools/ace-opt/ace-opt"))


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or
                     (ACE_OPT.is_file() and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC")),
                     "requires ace-opt, MLIR and LLVM")
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.cfg = normalize_config(json.loads((ROOT / "models/qwen-tiny-cross.json").read_text()))
        cls.plan = compile_kernels(cls.cfg, cls.out, ACE_OPT)
        cls.mlir = (cls.out / "opt.mlir").read_text()

    def test_request_dependencies(self):
        # Two layers, four query heads, three prompt chunks and two decode steps.
        graph = expand_graph(self.plan, 17, 129, 3)
        nodes = graph["nodes"]
        self.assertEqual(graph["count"], len(nodes))
        index = {}
        for i, n in enumerate(nodes):
            self.assertEqual((n["id"], n["request"]), (i, 17))
            self.assertTrue(all(0 <= dep < i for dep in n["deps"]))
            self.assertEqual(n["deps"], sorted(set(n["deps"])))
            index[n["op"], n["layer"], n["chunk"], n["step"], n["head"]] = i
        self.assertEqual(len(index), len(nodes))

        def node(op, layer=None, chunk=None, step=None, head=None):
            return index[op, layer, chunk, step, head]

        def requires(dst, *src):
            self.assertEqual(set(nodes[dst]["deps"]), set(src), nodes[dst])

        requires(node("P_EMBED", chunk=0))
        for block in range(1, 3):
            embed = node("P_EMBED", chunk=block)
            requires(embed, node("P_DOWN", 1, block - 1))
            requires(node("P_RMS", 1, block), embed, node("P_DOWN", 0, block))
            for layer in range(2):
                requires(node("P_ATTN", layer, block), node("P_KPACK", layer, block),
                         node("P_V", layer, block), node("P_ATTN", layer, block - 1))
        requires(node("P_PUBLISH", 0, 2), node("P_DOWN", 0, 2), node("P_DOWN", 1, 2))
        requires(node("FINAL_NORM", step=0), node("P_VISIBLE", 0, 2), node("P_VISIBLE", 1, 2))

        for step in (1, 2):
            embed = node("D_EMBED", step=step)
            requires(embed, node("SAMPLE", step=step - 1), node("P_VISIBLE", 1, 2))
            requires(node("D_RMS", 1, step=step), embed, node("D_ADD", 0, step=step))
            for layer in range(2):
                def d(op, head=None):
                    return node(op, layer, step=step, head=head)

                previous = node("P_VISIBLE", layer, 2) if step == 1 else node("D_VISIBLE", layer, step=1)
                requires(d("D_APPEND"), d("D_ROPE"), d("D_QKV_READY"), previous)
                requires(d("D_VISIBLE"), d("D_APPEND"))
                requires(d("D_QK", 0), d("D_ROPE"), d("D_VISIBLE"))
                for head in range(1, 4):
                    requires(d("D_QK", head), d("D_ROPE"), d("D_VISIBLE"), d("D_PV", head - 1))
                requires(d("D_O"), *(d("D_PV", head) for head in range(4)))
            requires(node("FINAL_NORM", step=step), node("P_VISIBLE", 1, 2), node("D_ADD", 1, step=step))
        requires(node("RELEASE"), node("SAMPLE", step=2))

    def test_cancellation(self):
        queued = expand_graph(self.plan, 9, 65, 0, cancelled=True)
        self.assertEqual(queued["nodes"], [])
        for generated, prefix, last in ((0, 64, "P_DOWN"), (1, 65, "SAMPLE"), (2, 65, "SAMPLE")):
            with self.subTest(generated=generated):
                nodes = expand_graph(self.plan, 9, 65, generated, cancelled=True, prefilled=prefix)["nodes"]
                self.assertEqual([n["op"] for n in nodes[-3:]], [last, "CANCEL", "RELEASE"])
                self.assertEqual(nodes[-2]["deps"], [nodes[-3]["id"]])
                self.assertEqual(nodes[-1]["deps"], [nodes[-2]["id"]])
                if not generated:
                    self.assertFalse({"P_PUBLISH", "P_VISIBLE", "SAMPLE"} & {n["op"] for n in nodes})

    def test_invalid_prefix(self):
        for generated, cancelled, prefix in ((0, False, 0), (0, True, 63), (0, True, 65),
                                             (0, True, 128), (1, True, 64), (-1, False, 65)):
            with self.subTest(generated=generated, prefix=prefix), self.assertRaises(ValueError):
                expand_graph(self.plan, 7, 65, generated, cancelled=cancelled, prefilled=prefix)
        for request in (0, 2**32, True):
            with self.subTest(request=request), self.assertRaises(ValueError):
                expand_graph(self.plan, request, 65, 1)
        # Fail quickly even if an overflow regression reaches the expansion loop.
        with patch("ace_compiler.graph.range", create=True, side_effect=AssertionError("overflow")):
            with self.assertRaises(ValueError):
                expand_graph(self.plan, 7, 2**32 - 1, 2)
        for change in (dict(layers=1), dict(chunk_m=32), dict(decode_commands_per_layer=16),
                       dict(graph=dict(self.plan["graph"], rules=[]))):
            with self.subTest(change=change.keys()), self.assertRaises(ValueError):
                expand_graph(dict(self.plan, **change), 7, 65, 1)

    def test_batch_graph_and_slot_reuse(self):
        report = json.loads(Path(__file__).with_name("detail_cross_result.json").read_text())
        inputs = json.loads((ROOT / "examples/framework/batch.json").read_text())
        inputs = [dict(r, arrival_epoch=0) for r in inputs]
        graph = expand_execution(self.plan, inputs, report)
        nodes = graph["nodes"]
        self.assertEqual(graph["count"], 500)
        self.assertEqual({n["request"] for n in nodes if n["epoch"] == 2}, {7, 42, 101})
        self.assertTrue(all(dep < n["id"] and nodes[dep]["epoch"] <= n["epoch"]
                            for n in nodes for dep in n["deps"]))
        edge, = graph["slot_reuse"]
        src, dst = nodes[edge["src"]], nodes[edge["dst"]]
        self.assertEqual((src["request"], src["op"], src["slot"]), (7, "RELEASE", 1))
        self.assertEqual((dst["request"], dst["op"], dst["slot"]), (203, "P_EMBED", 1))
        self.assertEqual(dst["deps"], [src["id"]])
        report["execution"]["decode_batches"][2] = [42, 101]
        with self.assertRaises(ValueError):
            expand_execution(self.plan, inputs, report)

    def test_corrupt_compiler_graph(self):
        for old, new in (("ace.graph_shape", "ace.missing"),
                         ("P_EMBED:CHUNK:HOST:0", "P_EMBED:CHUNK:HOST:1"),
                         ("P_Q:P_LAYER:ACE", "P_Q:P_LAYER:PIM"),
                         ("P_RMS:P_LAYER:HOST:1", "P_RMS:P_LAYER:HOST:0"),
                         ("NEXT_HEAD:D_PV:D_QK", "NEXT_HEAD:D_QK:D_QK"),
                         ("ace.graph_rules", "ace.missing")):
            with self.subTest(old=old):
                self.assertIn(old, self.mlir)
                with self.assertRaises(ValueError):
                    read_graph(self.cfg, self.mlir.replace(old, new, 1), 64)
        with self.assertRaises(ValueError):
            read_graph(self.cfg, self.mlir + self.mlir, 64)

    def test_runtime(self):
        exe = self.out / "test_graph"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", ROOT / "include",
                        "-I", self.out, ROOT / "runtime/ace_graph.c", Path(__file__).with_suffix(".c"),
                        "-o", exe], check=True)
        run = subprocess.run([exe], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        # Rejected events must leave the count unchanged. The two cancellations
        # occur at a prompt chunk boundary and after sampling, respectively.
        expected = [expand_graph(self.plan, 17, 65, 3),
                    expand_graph(self.plan, 9, 65, 0, cancelled=True, prefilled=64),
                    expand_graph(self.plan, 31, 1, 1, cancelled=True)]
        self.assertEqual(int(run.stdout), sum(g["count"] for g in expected))


if __name__ == "__main__":
    unittest.main()
