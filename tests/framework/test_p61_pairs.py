"""Synthetic four-arm audit checks and an opt-in rebuild of the measured drivers."""
import copy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/placement")]
import p61_pairs as audit


class DriverIdentity(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ACE_TEST_P6_DRIVERS") == "1", "requires the ACE and gem5 toolchain")
    def test_rebuild_measured_guests(self):
        import bench_p6_lmhead as head
        import p61_head
        bench = audit.bench
        original = audit.read(ROOT / "experiments/placement/p61_pairs.json")
        audit.check(original)
        control = audit.read(p61_head.ARCHIVE)
        p61_head.check(control)
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            driver = Path(bench.__file__)
            exp = bench.cache.experiment(parent, "current", driver,
                                         [driver.with_name("qwen7b_tp_driver.c")], fresh=True)
            cfg = exp / f"qwen2.5_7b_2l_{audit.SUITE}.json"
            bench.write(cfg, bench.QWEN7B_2L_CFG)
            bench.build_drivers(exp, cfg, [audit.BUNDLE])
            rebuilt = audit.metadata(exp)
            self.assertEqual(rebuilt["build"], original["source"]["build"])
            self.assertEqual(rebuilt["tools"], original["source"]["tools"])
            self.assertEqual(rebuilt["tools"], control["source"]["provenance"]["tools"])
            self.assertEqual(audit.digest(head.build_driver(parent / "head")), control["source"]["elf_sha256"])


def fake_source():
    build = dict.fromkeys(audit.BUILD_FILES, "1"*64)
    provenance = "a"*64
    return dict(build=build, provenance_sha256=provenance, revision="0"*40, dirty=True,
                tools=dict.fromkeys(audit.TOOLS, "2"*64), files=dict.fromkeys(audit.SOURCES, "3"*64),
                bundle_sha256=audit.receipt_hash(audit.bundle_inputs(provenance), build, audit.BUILD_FILES))


def fake_row(task, source):
    inputs = audit.run_inputs(task, source)
    artifacts = dict.fromkeys(audit.RUN_FILES, "4"*64)
    mode, m, b, kv = task[7:11]
    p = int(mode != "decode")
    d = b if mode != "prefill" else 0
    ticks = {"prefill": 780, "decode": 390, "serial": 1170, "cross": 975}[mode]*10**6
    channels = {k: [0]*4 for k in (*audit.COUNTERS, *audit.EXTRA)}
    matrix = int(bool(d))*932184064 + d*4096*(kv+1)
    channels.update(receipt_sha256=audit.receipt_hash(inputs, artifacts, audit.RUN_FILES), read=[64]*4,
                    ticks=ticks, pimRefreshCount=[ticks//1950000]*4, pimMaxQuantumTicks=[d*100]*4,
                    pimOpsSubmitted=[d]*4, pimChunksCompleted=[d]*4, pimQuantaCompleted=[d*10]*4,
                    pimMacOps=[d*(466092032+14336*(kv+1))//4]*4, matrix=[matrix//4]*4)
    t = dict.fromkeys(audit.PHASES, p*100.)
    t.update(barrier_us=p*10., prefill_us=p*770., decode_us=380. if d else 0.)
    return dict(guest_args=inputs["guest_args"], artifacts=artifacts, channels=channels,
                roi_begin_tick=100, roi_end_tick=ticks+100, roi_2l_us=ticks/1e6,
                per_core_matrix_ops=[p*m*466092032//4096]*8+[0], independent_decode_requests=d,
                commands=14+16*d if d else 0, kv_publications=2*d, kv_visible_bytes=d*4096,
                pim_burst_bytes=matrix+4096*d, active_ticks=100*d, overlap_ticks=50*d,
                prefill_overlap_ticks=25*d if mode == "cross" else 0, phase_prof=t)


class Audit(unittest.TestCase):
    def setUp(self):
        self.source = fake_source()
        self.rows = {tag: fake_row(t, self.source) for tag, t in audit.tasks(ROOT).items()}
        self.tag = next(tag for tag in self.rows if tag.endswith("_cross"))

    def test_complete_four_arm_groups(self):
        data = audit.report(self.source, self.rows, [])
        audit.check(json.loads(json.dumps(data)))
        self.assertTrue(data["complete"])
        self.assertEqual(len(data["pairs"]), 3)
        self.assertEqual({p["serial_over_cross"] for p in data["pairs"].values()}, {1.2})
        self.assertEqual(data["rates"][self.tag]["decode_tokens_per_s_2l"], 1e6/975)
        self.assertEqual(data["rates"][self.tag]["prefill_tokens_per_s_2l"], 64e6/975)
        self.assertNotIn("proj_28l", json.dumps(data))
        data["rates"][self.tag]["decode_tokens_per_s_2l"] *= 2
        with self.assertRaises(ValueError):
            audit.check(data)

    def test_partial_is_explicit_and_no_pair_from_missing_control(self):
        del self.rows[self.tag]
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.report(self.source, self.rows, [])
        data = audit.report(self.source, self.rows, [], partial=True)
        audit.check(data, partial=True)
        with self.assertRaises(ValueError):
            audit.check(data)
        self.assertFalse(data["complete"])
        self.assertEqual(data["missing"], [self.tag])
        self.assertNotIn(self.tag.rsplit("_", 1)[0], data["pairs"])

    def test_reject_bad_semantics_even_when_rebuilding_report(self):
        for key, value in (("commands", 0), ("independent_decode_requests", 0), ("kv_publications", 0),
                           ("roi_end_tick", 0), ("prefill_overlap_ticks", 0), ("pim_burst_bytes", 0),
                           ("per_core_matrix_ops", [0]*9), ("guest_args", ["serial"]), ("run.log", "private")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.rows)
                rows[self.tag][key] = value
                audit.report(self.source, rows, [])
        for key in ("pimMacOps", "pimRefreshCount", "pimRefreshDeadlineMisses", "matrix", "pimChunksCompleted"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.rows)
                rows[self.tag]["channels"][key][0] += 10
                audit.report(self.source, rows, [])
        self.rows[self.tag]["phase_prof"]["ffn_us"] = float("nan")
        with self.assertRaisesRegex(ValueError, "phase"):
            audit.report(self.source, self.rows, [])

    def test_missing_and_invalid_receipts_never_call_runner(self):
        with TemporaryDirectory() as tmp, patch.object(audit, "metadata", return_value=self.source), \
                patch.object(audit.bench, "run_case") as runner:
            root = Path(tmp)
            run = root/"runs"/self.tag
            run.mkdir(parents=True)
            (run/"run.log").write_text("panic: /private/host/path")
            data = audit.collect([root], partial=True)
            self.assertEqual(data["rows"], {})
            self.assertEqual(data["failures"][0]["status"], "panic")
            self.assertNotIn("private", json.dumps(data))
            (run/"receipt.json").write_text("{}")
            with self.assertRaises(ValueError):
                audit.collect([root], partial=True)
            runner.assert_not_called()

    def test_artifact_identity_and_duplicate_retries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/"runs"/self.tag
            run.mkdir(parents=True)
            (run/"receipt.json").write_text("{}")
            with patch.object(audit, "metadata", return_value=self.source), \
                    patch.object(audit, "read_completed", return_value=self.rows[self.tag]):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    audit.collect([root, root], partial=True)
            with patch.object(audit, "metadata", side_effect=[self.source, dict(self.source, dirty=False)]):
                with self.assertRaisesRegex(ValueError, "different experiment"):
                    audit.collect([root/"other", root], partial=True)
        self.rows[self.tag]["artifacts"]["stats.txt"] = "f"*64
        with self.assertRaisesRegex(ValueError, "identity"):
            audit.report(self.source, self.rows, [])

    def test_parser_sees_verified_snapshot_even_if_original_disappears(self):
        with TemporaryDirectory() as tmp, patch.object(audit.bench.subprocess, "run") as launch:
            root = Path(tmp)
            task = audit.tasks(root)[self.tag]
            run, elf = root/"runs"/self.tag, task[6]
            run.mkdir(parents=True)
            elf.parent.mkdir()
            (root/"provenance.json").write_bytes(b"{}")
            (elf.parent/"receipt.json").write_bytes(b"{}")
            elf.write_bytes(b"synthetic")
            self.source.update(provenance_sha256=audit.digest(root/"provenance.json"),
                               bundle_sha256=audit.digest(elf.parent/"receipt.json"))
            self.source["build"][audit.ELF] = audit.digest(elf)
            for name in audit.RUN_FILES:
                (run/name).write_bytes(b"{}")
            inputs = audit.run_inputs(task, self.source)
            audit.bench.cache.finish(run, inputs, audit.RUN_FILES)

            def inspect(snapshot_task):
                (run/"receipt.json").unlink()
                folder = snapshot_task[0]/"runs"/self.tag
                self.assertNotEqual(folder, run)
                self.assertTrue(audit.bench.cache.reuse(folder, inputs, audit.RUN_FILES))
                return {}

            with patch.object(audit.bench, "run_case", side_effect=inspect), patch.object(audit, "verify_raw"):
                audit.read_completed(task, self.source)
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
