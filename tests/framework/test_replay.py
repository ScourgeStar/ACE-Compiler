"""Physical arrival, cancellation and timing checks for ace-run --replay."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import OPT, build, digest, read, run, write
from ace_compiler.replay import _audit, _encode, metrics, read_arrivals, replay

CONFIG = ROOT / "models/qwen-tiny-cross.json"
SAMPLES = ROOT / "examples/framework"


def row(rid, arrival=0, **fields):
    return dict(dict(id=rid, prompt=[1, 9], arrival_ns=arrival, max_new_tokens=4), **fields)


class ReplayProtocolTests(unittest.TestCase):
    def test_retained_gem5_trace(self):
        report = read(Path(__file__).with_name("replay_gem5_result.json"))
        rows = read(SAMPLES / "arrivals.json")
        rows[0].update(arrival_ns=100, cancel_ns=4_600_000)
        rows[2].update(arrival_ns=3_700_000)
        rows[4].update(arrival_ns=7_400_000)
        rows.insert(0, row(73, prompt=[5]*65, cancel_ns=1))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mixed.json"
            write(path, rows)
            requests = read_arrivals(path, read(CONFIG))
            write(path, requests)
            # The retained gem5 trace was serialized on Linux.
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
            self.assertEqual(digest(path), report["requests_sha256"])
        results, stats, device = report["requests"], report["execution"], report["device"]
        plan = dict(chunk_m=64, layers=2, graph=dict(heads=4), decode_commands_per_layer=15)
        _audit(requests, results, stats["timed_events"], stats, plan, report["memory"], False, False)
        self.assertEqual(report["metrics"], metrics(results, stats["elapsed_ns"]))
        self.assertEqual(results[0]["prefilled"], 64)
        self.assertEqual(results[1]["token_ids"], [137, 53])
        self.assertIsNone(results[3]["slot"])
        self.assertEqual(stats["slots"], [0, 0, 1, None, 0, 0])
        self.assertEqual(device["rank_jobs"], sum(c["OpsSubmitted"] for c in device["channels"]))
        self.assertEqual(device["detail_counters"]["pimDetailedCommands"], stats["commands"])
        self.assertLessEqual(stats["elapsed_ns"]*1000, device["roi_end_tick"]-device["roi_begin_tick"])

    def test_order_and_wire_format(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "requests.json"
            write(path, [row(1, 2**40), row(3, 2, cancel_ns=2**42), row(2, 2)])
            requests = read_arrivals(path, read(CONFIG))
            self.assertEqual([r["id"] for r in requests], [3, 2, 1])
            dest = Path(d) / "input.bin"
            _encode(dest, requests, dict(slots=2, capacity=6, decode_batch=2, window_bytes=4096),
                    True)
            self.assertEqual(struct.unpack_from("<7IQ4I2Q2I", dest.read_bytes()),
                             (0x41434554, 1, 2, 3, 6, 1, 2, 4096, 3, 2, 4, 2**32-1,
                              2, 2**42, 1, 9))

    def test_invalid_arrivals(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "requests.json"
            for rows in ([], [row(1), row(1)], [row(2, 10, cancel_ns=9)],
                         [row(2, -1)], [row(2, 2**64-1)], [row(2, False)],
                         [row(2, cancel_ns=True)], [row(2, cancel_ns=2**64)],
                         [row(2, arrival_epoch=0)], [row(2, prompt=[256])],
                         [dict(id=1, prompt=[1], max_new_tokens=1)]):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    write(path, rows)
                    read_arrivals(path, read(CONFIG))

    def test_request_and_gap_distributions(self):
        rows = [dict(arrival_ns=2, admitted_ns=4, finish_ns=30, token_ns=[10, 14, 30],
                     finish_reason="length"),
                dict(arrival_ns=3, admitted_ns=10, finish_ns=24, token_ns=[18, 24],
                     finish_reason="eos"),
                dict(arrival_ns=7, admitted_ns=8, finish_ns=40, token_ns=[15],
                     finish_reason="cancelled")]
        report = metrics(rows, elapsed_ns=50)
        self.assertEqual(report["ttft_ns"], dict(count=2, mean=11.5, p50=8, p95=15, p99=15, max=15))
        self.assertEqual(report["queue_ns"]["mean"], 4.5)
        self.assertEqual(report["tpot_ns"]["mean"], 8)
        self.assertAlmostEqual(report["itl_ns"]["mean"], 26/3)
        self.assertEqual(report["output_tokens_per_s"], 120_000_000)
        self.assertEqual(report["completed_per_s"], 40_000_000)
        self.assertEqual(metrics(rows[2:])["ttft_ns"]["count"], 0)
        self.assertIsNone(metrics([])["itl_ns"]["p99"])
        self.assertIsNone(metrics([])["output_tokens_per_s"])
        with self.assertRaises(ValueError):
            metrics(rows, 39)

    def test_detect_mistimed_commits_and_late_cancellation(self):
        requests = [row(1, eos_token=None, cancel_ns=8)]
        result = dict(id=1, slot=0, admitted_ns=0, token_ids=[137, 53], token_ns=[5, 10],
                      finish_ns=12, finish_reason="cancelled")
        events = [dict(epoch=0, start_ns=0, end_ns=5, prefill=1, chunk=2, decodes=[]),
                  dict(epoch=1, start_ns=6, end_ns=10, prefill=0, chunk=0, decodes=[1])]
        stats = dict(epochs=2, chunks=1, decode_steps=1, commands=30, graph_events=96,
                     publications=2, paired_steps=0, paired_in_flight_ticks=0, arena_bytes=100,
                     plan_callbacks=0, elapsed_ns=12)
        plan = dict(chunk_m=64, layers=2, graph=dict(heads=4), decode_commands_per_layer=15)
        layout = dict(slots=1, decode_batch=1, arena_bytes=100)

        def audit(output=result, steps=events, counters=stats):
            _audit(requests, [dict(output)], steps, dict(counters), plan, layout, False, True)

        audit()
        for bad in (dict(token_ns=[5, 8]), dict(admitted_ns=1), dict(finish_ns=9),
                    dict(finish_reason="length")):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                audit(dict(result, **bad))
        with self.assertRaises(ValueError):
            audit(steps=[events[0], dict(events[1], start_ns=8)])
        with self.assertRaises(ValueError):
            audit(counters=dict(stats, commands=60))


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1" or os.getenv("ACE_REPLAY_BUNDLE"),
                     "requires an ACE bundle or the framework toolchain")
class ReplayEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name)
        if "ACE_REPLAY_BUNDLE" in os.environ:
            cls.bundle = Path(os.environ["ACE_REPLAY_BUNDLE"]).resolve()
        else:
            cls.bundle = cls.tmp / "model"
            build(CONFIG, None, cls.bundle, Path(os.environ.get("ACE_OPT", OPT)))

    def execute(self, rows, **options):
        path = self.tmp / f"{self._testMethodName}.json"
        write(path, rows)
        return replay(self.bundle, path, path.with_suffix(""), **options)

    def test_partial_prefix_releases_slot_without_publication(self):
        report = self.execute([row(2**32-1, prompt=[5]*65, cancel_ns=1),
                               row(7, 1, max_new_tokens=2)], slots=1)
        cancelled, completed = report["requests"]
        self.assertEqual(cancelled["prefilled"], 64)
        self.assertEqual(cancelled["token_ids"], [])
        self.assertEqual(cancelled["finish_reason"], "cancelled")
        self.assertEqual(cancelled["finish_ns"], completed["admitted_ns"])
        self.assertEqual(completed["token_ids"], [137, 53])
        self.assertEqual(report["execution"]["slots"], [0, 0])
        self.assertEqual(report["execution"]["publications"], 2)

    def test_decoder_release_and_last_cancellation(self):
        report = self.execute([row(1, cancel_ns=1)])
        o = report["requests"][0]
        self.assertEqual(o["finish_reason"], "cancelled")
        self.assertEqual(o["token_ids"], [137])
        self.assertGreaterEqual(o["finish_ns"], o["first_token_ns"])
        self.assertEqual(report["execution"]["epochs"], 1)
        self.assertEqual(report["metrics"]["completed"], 0)

    def test_idle_and_terminal_eos(self):
        report = self.execute([row(1, eos_token=137, cancel_ns=1),
                               row(2, 10_000_000, eos_token=53)])
        first, second = report["requests"]
        self.assertEqual([first["finish_reason"], second["finish_reason"]], ["eos", "eos"])
        self.assertEqual(second["token_ids"], [137, 53])
        self.assertGreaterEqual(second["admitted_ns"], 10_000_000)
        self.assertEqual(first["slot"], second["slot"])
        self.assertEqual(report["execution"]["epochs"], 3)

    def test_all_cancel_before_admission(self):
        report = self.execute([row(9, cancel_ns=0), row(7, 2000, cancel_ns=2000)])
        self.assertEqual(report["metrics"]["cancelled"], 2)
        self.assertEqual(report["metrics"]["admitted"], 0)
        self.assertEqual(report["execution"]["epochs"], 0)
        self.assertEqual(report["execution"]["graph_events"], 0)

    def test_replay_matches_batch(self):
        batch = run(self.bundle, SAMPLES / "batch.json", self.tmp / "reference",
                    engine="host", slots=3, decode_batch=2)
        modes = [("host", "serial"), ("host", "cross")]
        if os.getenv("ACE_SDE"):
            modes.append(("sde", "cross"))
        for engine, policy in modes:
            with self.subTest(engine=engine, policy=policy):
                report = replay(self.bundle, SAMPLES / "arrivals.json", self.tmp / (engine+policy),
                                engine=engine, policy=policy, slots=3, decode_batch=2)
                self.assertEqual([r["token_ids"] for r in report["requests"] if r["token_ids"]],
                                 [r["token_ids"] for r in batch["requests"]])
                self.assertEqual(report["execution"]["events"], batch["execution"]["events"])
                self.assertEqual(report["execution"]["decode_batches"],
                                 batch["execution"]["decode_batches"])
                self.assertEqual(report["execution"]["paired_steps"], 3 if policy == "cross" else 0)
                self.assertEqual(report["metrics"]["cancelled"], 1)
                self.assertIsNone(report["requests"][3]["admitted_ns"])

    def test_guest_rejects_invalid_binary(self):
        path = self.tmp / "malformed.bin"
        _encode(path, [row(i, cancel_ns=None, eos_token=None) for i in (3, 4)],
                dict(slots=1, capacity=6, decode_batch=1, window_bytes=602112), False)
        data = path.read_bytes()
        duplicate = bytearray(data)
        struct.pack_into("<I", duplicate, struct.calcsize("<7IQ4I2Q2I"), 3)
        for invalid in (duplicate, data[:-1], data + b"x"):
            path.write_bytes(invalid)
            proc = subprocess.run([self.bundle / "ace-host", "--replay", self.bundle / "weights.bin",
                                   path, self.tmp / "invalid.out"], capture_output=True)
            self.assertEqual(proc.returncode, 1)
            self.assertFalse((self.tmp / "invalid.out").exists())


if __name__ == "__main__":
    unittest.main()
