"""Observe actual layer order and host prefix allocations on a resident worker."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import OPT, build, read, write
from ace_compiler.service import Session


def probe_bundle(directory, depth):
    config = read(ROOT / "models/qwen-tiny-cross.json")
    config["num_hidden_layers"] = depth
    path, bundle = directory / "config.json", directory / "model"
    write(path, config)
    invoke = subprocess.run

    def instrument(cmd, **kwargs):
        if "-DACE_HOST_REFERENCE" in cmd:
            cmd = [*cmd, Path(__file__).with_suffix(".c"),
                   "-Wl,--wrap=ace_graph_layer,--wrap=ace_aligned64_alloc"]
        return invoke(cmd, **kwargs)

    with patch("ace_compiler.framework.subprocess.run", instrument):
        build(path, None, bundle, Path(os.environ.get("ACE_OPT", OPT)), placement="staggered")
    return bundle


def serve(bundle, directory, policy):
    def req(i, n, tokens):
        return dict(id=i, prompt=[i]*n, max_new_tokens=tokens)

    with Session(bundle, directory, engine="host", policy=policy,
                 slots=3, decode_batch=2, capacity=138) as session:
        session.submit([req(10, 1, 4), req(20, 129, 2), req(30, 65, 3),
                        req(40, 65, 1), req(50, 65, 1)])
        session.step()
        session.step()
        # Cancelling a decoder must preserve request 20's first 64 rows.
        session.cancel(10)
        for _ in range(5):
            session.step()
        # Request 20 retired during 30's first chunk. Now abandon 40's
        # partial prefix and let 50 reuse it while 30 finishes decoding.
        session.cancel(40)
        session.drain()
        result = session.run()
    logs = (directory / "worker.log").read_text().splitlines()
    layers = [line.split()[1] for line in logs if line.startswith("layer ")]
    return result, layers, logs


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires the ACE toolchain")
class LayerSkewTests(unittest.TestCase):
    def test_order_and_reuse(self):
        for depth in (1, 2, 3):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model = probe_bundle(root, depth)
                cross, order, logs = serve(model, root / "cross", "cross")
                serial, baseline, _ = serve(model, root / "serial", "serial")
                # One BF16 plane per K/V and layer, independent of slot count.
                self.assertEqual(logs.count(f"allocation {138 * 64 * 2}"), 2*depth)
                self.assertEqual(cross["metrics"]["cancelled"], 2)
                self.assertEqual([len(r["token_ids"]) for r in cross["requests"]], [2, 2, 3, 0, 1])
                self.assertEqual([r["token_ids"] for r in cross["requests"]],
                                 [r["token_ids"] for r in serial["requests"]])
                self.assertEqual(cross["execution"]["commands"], serial["execution"]["commands"])
                # The first epoch contains only P10. Epoch two pairs D10 with P20.
                pre = [f"P20.{i}" for i in range(depth)]
                dec = [f"D10.{i}" for i in range(depth)]
                self.assertEqual(baseline[depth:3*depth], dec + pre)
                paired = [item for pair in zip(dec, pre) for item in pair]
                self.assertEqual(order[depth:3*depth], pre + dec if depth == 1 else paired)


if __name__ == "__main__":
    unittest.main()
