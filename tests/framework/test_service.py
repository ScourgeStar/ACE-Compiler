"""Resident inference, boundary semantics and the public loopback interface."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import OPT, build, read, run
from ace_compiler.graph import execution_from_result
from ace_compiler.service import Conflict, Session

BATCH = ROOT / "examples/framework/batch.json"


def row(rid, **kwargs):
    return dict(dict(id=rid, prompt=[1, 9], max_new_tokens=4), **kwargs)


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or os.getenv("ACE_LIVE_BUNDLE"),
                     "requires the framework toolchain or a Qwen-Tiny bundle")
class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        if "ACE_LIVE_BUNDLE" in os.environ:
            cls.bundle = Path(os.environ["ACE_LIVE_BUNDLE"]).resolve()
        else:
            cls.bundle = cls.root / "model"
            build(ROOT / "models/qwen-tiny-cross.json", None, cls.bundle,
                  Path(os.environ.get("ACE_OPT", OPT)))

    def test_resident_matches_batch(self):
        expected = run(self.bundle, BATCH, self.root / "batch", engine="host", slots=3,
                       decode_batch=2, verify=True)
        for engine in ["host"] + (["sde"] if os.getenv("ACE_SDE") else []):
            with self.subTest(engine=engine), Session(self.bundle, self.root / engine,
                    slots=3, decode_batch=2, engine=engine) as session:
                session.submit(read(BATCH))
                session.drain()
                report = session.run()
                for key in ("events", "decode_batches", "commands", "graph_events", "slots"):
                    self.assertEqual(report["execution"][key], expected["execution"][key])
                for key in ("token_ids", "finish_reason", "valid_kv"):
                    self.assertEqual([r[key] for r in report["requests"]],
                                     [r[key] for r in expected["requests"]])

    def test_partial_and_decode_reuse(self):
        with Session(self.bundle, self.root / "reuse", slots=1, capacity=68) as s:
            s.submit([row(1, prompt=[3]*65), row(2), row(3)])
            s.step()
            self.assertEqual(s.status(1)["prefilled"], 64)
            self.assertEqual(s.cancel(1), s.cancel(1))
            s.cancel(2)
            s.step()
            self.assertEqual(s.status(3)["token_ids"], [137])
            s.step()
            s.cancel(3)
            s.submit(row(4, eos_token=53))
            s.drain()
            report = s.run()
            self.assertEqual([r["token_ids"] for r in report["requests"]],
                             [[], [], [137, 53], [137, 53]])
            self.assertEqual(report["execution"]["slots"], [0, None, 0, 0])
            self.assertEqual(report["execution"]["publications"], 4)
            self.assertEqual(report["metrics"]["cancelled"], 3)
            self.assertEqual(s.status(4)["finish_reason"], "eos")
            graph = execution_from_result(self.bundle, s.out / "result.json")
            self.assertEqual(len(graph["slot_reuse"]), 2)
            self.assertEqual([n["request"] for n in graph["nodes"] if n["op"] == "CANCEL"], [1, 3])
            self.assertFalse(any(n["request"] == 2 for n in graph["nodes"]))
            for n in graph["nodes"]:
                if n["op"] == "CANCEL":
                    self.assertIsNone(n["epoch"])
                    self.assertEqual(n["boundary_ns"], s.status(n["request"])["finish_ns"])
            with self.assertRaises(Conflict):
                s.cancel(4)

    def test_decode_each_prefill_slice(self):
        if read(self.bundle / "manifest.json").get("prefill_slice_version") != 1:
            self.skipTest("external bundle predates sliced Prefill")
        for policy in ("serial", "cross"):
            with self.subTest(policy=policy), Session(
                    self.bundle, self.root / f"slices-{policy}", slots=2,
                    decode_batch=2, policy=policy, prefill_slice_layers=1) as s:
                s.submit([row(1), row(2, max_new_tokens=2)])
                s.step()
                self.assertEqual(s.status(1)["prefilled"], 0)
                self.assertEqual(s.status(1)["token_ids"], [])
                s.step()
                self.assertEqual(s.status(1)["prefilled"], 2)
                self.assertEqual(s.status(1)["token_ids"], [137])
                s.step()
                self.assertEqual(s.status(1)["token_ids"], [137, 53])
                self.assertEqual(s.status(2)["prefilled"], 0)
                self.assertEqual(s.status(2)["token_ids"], [])
                s.step()
                self.assertEqual(s.status(1)["token_ids"], [137, 53, 191])
                self.assertEqual(s.status(2)["token_ids"], [137])
                s.drain()
                report = s.run()
                stats = report["execution"]
                self.assertEqual((stats["prefill_layers"], stats["chunks"]), (4, 2))
                self.assertEqual(stats["paired_steps"], 2 if policy == "cross" else 0)
                self.assertEqual(stats["decode_batches"], [[], [], [1], [1], [2, 1]])
                self.assertEqual([(e["layer_begin"], e["layer_end"]) for e in s.events],
                                 [(0, 1), (1, 2), (0, 1), (1, 2), (0, 0)])
                self.assertEqual([r["token_ids"] for r in report["requests"]],
                                 [[137, 53, 191, 248], [137, 53]])
                graph = execution_from_result(self.bundle, s.out / "result.json")
                p2 = [n for n in graph["nodes"] if n["request"] == 2]
                self.assertEqual([(n["layer"], n["epoch"]) for n in p2 if n["op"] == "P_DOWN"],
                                 [(0, 2), (1, 3)])
                self.assertEqual([n["epoch"] for n in p2 if n["op"] == "P_VISIBLE"], [3, 3])
                self.assertEqual([n["epoch"] for n in p2 if n["op"] == "SAMPLE"], [3, 4])

    def test_cancel_between_layers_then_reuse(self):
        if read(self.bundle / "manifest.json").get("prefill_slice_version") != 1:
            self.skipTest("external bundle predates sliced Prefill")
        with Session(self.bundle, self.root / "slice-cancel", slots=1, capacity=68,
                     prefill_slice_layers=1) as s:
            s.submit([row(1), row(2, prompt=[3]*65), row(3, max_new_tokens=1)])
            s.step()
            s.cancel(1)  # One layer on the first chunk, no prompt rows committed.
            s.step()
            s.step()
            s.step()
            self.assertEqual(s.status(2)["prefilled"], 64)
            self.assertEqual(s.status(2)["token_ids"], [])
            s.cancel(2)  # One layer on the last chunk, still no published KV.
            s.drain()
            report = s.run()
            self.assertEqual([r["prefilled"] for r in report["requests"]], [0, 64, 2])
            self.assertEqual([r["token_ids"] for r in report["requests"]], [[], [], [137]])
            stats = report["execution"]
            self.assertEqual(stats["slots"], [0, 0, 0])
            self.assertEqual((stats["prefill_layers"], stats["chunks"]), (6, 4))
            self.assertEqual(stats["publications"], 2)
            self.assertEqual(report["metrics"]["cancelled"], 2)
            graph = execution_from_result(self.bundle, s.out / "result.json")
            self.assertEqual(len(graph["slot_reuse"]), 2)
            cancelled = [n for n in graph["nodes"] if n["request"] in (1, 2)]
            self.assertEqual([n["request"] for n in cancelled if n["op"] == "CANCEL"], [1, 2])
            self.assertEqual([n["epoch"] for n in cancelled if n["op"] == "P_DOWN"], [0, 1, 2, 3])
            self.assertFalse(any(n["op"] in ("P_VISIBLE", "SAMPLE") for n in cancelled))

    def test_atomic_input_and_backlog(self):
        with Session(self.bundle, self.root / "backlog", capacity=5, max_pending=2) as s:
            r = row(9)
            s.submit(r)
            r["prompt"][0] = 19
            for invalid in ([], row(0), row(2, max_new_tokens=5), row(2, arrival_epoch=0),
                            row(2, arrival_ns=0), [row(2), row(2)]):
                with self.assertRaises(ValueError):
                    s.submit(invalid)
            with self.assertRaises(OverflowError):
                s.submit([row(2), row(3)])
            with self.assertRaises(Conflict):
                s.submit([row(2), row(9)])
            self.assertEqual(s.status()["pending"], 1)
            s.submit(row(2))
            s.drain()
            with self.assertRaises(Conflict):
                s.submit(row(3))
            report = s.run()
            self.assertEqual(report["requests"][0]["token_ids"], [137, 53, 191, 248])
            self.assertEqual(read(s.out / "requests.json")[0]["prompt"], [1, 9])

    def test_empty_and_cancel_all(self):
        for count in (0, 2):
            with Session(self.bundle, self.root / f"empty{count}") as s:
                for i in range(1, count+1):
                    s.submit(row(i))
                    s.cancel(i)
                s.drain()
                report = s.run()
                self.assertEqual(report["execution"]["epochs"], 0)
                self.assertEqual(report["metrics"]["cancelled"], count)

    def test_in_flight_cancel_and_arrival(self):
        # Pause the first response between the worker commit and Python's
        # sampling boundary. No sleep-based assumptions about host speed.
        with Session(self.bundle, self.root / "concurrent") as s:
            sent, resume = threading.Event(), threading.Event()
            original = s.worker.send

            def send(*words):
                response = original(*words)
                if words == (3,) and not sent.is_set():
                    sent.set()
                    if not resume.wait(10):
                        raise TimeoutError("submission blocked during worker step")
                return response

            s.worker.send = send
            s.submit(row(1, eos_token=137))
            worker = threading.Thread(target=s.step)
            worker.start()
            try:
                self.assertTrue(sent.wait(10))
                s.cancel(1)
                s.submit(row(2, max_new_tokens=1))
            finally:
                resume.set()
                worker.join(10)
            self.assertFalse(worker.is_alive())
            s.drain()
            report = s.run()
            self.assertEqual([r["finish_reason"] for r in report["requests"]], ["eos", "length"])
            self.assertEqual(report["execution"]["slots"], [0, 0])

    def test_http_lifecycle(self):
        out = self.root / "http"
        args = [sys.executable, "-B", "-m", "ace_compiler", "serve", "--bundle", self.bundle,
                "--out", out, "--port", "0", "--max-pending", "2", "--capacity", "512"]
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        env = dict(os.environ, PYTHONPATH=str(ROOT / "python")+os.pathsep+os.getenv("PYTHONPATH", ""))
        with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True) as proc:
            try:
                endpoint = json.loads(proc.stdout.readline())
                self.assertTrue(endpoint["url"].startswith("http://127.0.0.1:"))

                def call(method, path, body=None, expected=200):
                    request = urllib.request.Request(endpoint["url"]+path, method=method,
                              data=None if body is None else json.dumps(body).encode())
                    try:
                        response = client.open(request, timeout=10)
                    except urllib.error.HTTPError as error:
                        response = error
                    with response:
                        self.assertIn(response.status, expected if isinstance(expected, tuple) else (expected,))
                        return json.load(response)

                self.assertEqual(call("GET", "/status")["pending"], 0)
                call("GET", "/requests/42", expected=404)
                call("POST", "/requests", row(0), 400)
                call("POST", "/requests", [row(1), row(2), row(3)], 429)
                call("POST", "/requests", [row(1, max_new_tokens=510), row(2)], 202)
                # A very fast worker can finish before the DELETE reaches the server.
                state = call("GET", "/requests/1")
                self.assertEqual(state["id"], 1)
                deleted = call("DELETE", "/requests/1", expected=(202, 409))
                if "error" in deleted:
                    self.assertEqual(deleted["error"], "request already finished")
                    self.assertEqual(call("GET", "/requests/1")["finish_reason"], "length")
                call("POST", "/requests", row(2), 409)
                call("POST", "/drain", expected=202)
                self.assertEqual(proc.wait(timeout=20), 0)
                report = read(out / "result.json")
                self.assertEqual(report["requests"][1]["token_ids"], [137, 53, 191, 248])
                self.assertIn(report["requests"][0]["finish_reason"], ("cancelled", "length"))
                self.assertEqual(read(out / "endpoint.json"), endpoint)
            finally:
                if proc.poll() is None:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
