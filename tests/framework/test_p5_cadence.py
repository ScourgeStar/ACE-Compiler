"""Whole-stream scheduling must preserve the train/test and 2L/28L boundaries."""
import copy
import io
import os
import subprocess
from pathlib import Path
import sys
from types import SimpleNamespace
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/"experiments/placement"
sys.path.insert(0, str(HERE))
import p5_cadence_report as report
from ace_compiler.cadence import fit_cadence, validate_cohort
from ace_compiler.deployment import (apply_compiled_options, recommend, runtime_options,
                                     validate_deployment)
from ace_compiler.framework import GEM5, OPT, digest, read, write

TRAIN = HERE/"p5_depth28_train.json"
TEST = HERE/"p5_depth28_test.json"
DESIGN = HERE/"p5_design.json"
LOCK = HERE/"p5_locked.json"
CFG = report.CFG
P5_REVISION = "5e84b8e09507ae2b55885a74ee5a0e917ffaafa6"


class CadenceTests(unittest.TestCase):
    def setUp(self):
        self.training = read(TRAIN)
        self.spec = read(DESIGN)

    def test_work_and_decision(self):
        self.assertEqual(self.spec, report.design())
        self.assertEqual(report.freeze(TRAIN), read(LOCK))
        self.assertEqual(read(LOCK)["train_sha256"], digest(TRAIN))
        plan = fit_cadence(CFG, self.training, self.spec)
        self.assertEqual(validate_deployment(CFG, plan), plan)
        self.assertEqual(plan["selected"]["source"], "matched-service-cohort")
        self.assertEqual(plan["selected"]["elapsed_ns"], 44103215)
        self.assertEqual(plan["selected"]["good_requests"], 5)
        actual = runtime_options(plan, "gem5")
        self.assertEqual((actual["policy"], actual["slots"], actual["decode_batch"],
                          actual["prefill_slice_layers"]), ("cross", 5, 4, 4))
        self.assertEqual(actual["pim_quantum_divisor"], 8)
        self.assertEqual(runtime_options(plan, "sde", live=True)["capacity"], 64)
        self.assertFalse(plan["replica_bytes"])
        self.assertEqual(len(plan["candidates"]), 4)
        with self.assertRaisesRegex(ValueError, "performance profile"):
            recommend(CFG, profile=self.training)
        with self.assertRaisesRegex(ValueError, "model or cohort"):
            fit_cadence(dict(CFG, hidden_size=3584), self.training, self.spec)

    def test_invalid_measurements(self):
        for op in (
            lambda d: d.update(split="test"),
            lambda d: d.update(workload_sha256=self.spec["test"]["workload_sha256"]),
            lambda d: d["hardware"].update(cores=9),
            lambda d: d["cases"].pop(),
            lambda d: d.update(cases=d["cases"][:2]),
            lambda d: d["cases"].append(d["cases"][0]),
            lambda d: d["reference"].update(max_abs_logits=-1),
            lambda d: d["reference"].update(max_abs_kv=0.01),
            lambda d: d["cases"][0]["samples"][0].update(kv=257),
            lambda d: d["cases"][0]["samples"][0].update(end=3),
            lambda d: d["cases"][0]["cross"].update(refresh_misses=1),
            lambda d: d["cases"][0]["serial"].update(commands=1),
            lambda d: d["cases"][0]["serial"].update(good_requests=5),
            lambda d: d["cases"][-1]["cross"].update(ttft_p99_ns=90000000),
            lambda d: d["cases"][0]["batch_histogram"].update({"1": 7}),
            lambda d: d["cases"][0]["cross"].update(receipt_sha256=d["cases"][0]["serial"]["receipt_sha256"]),
            lambda d: [r[p].update(matrix_ops=1) for r in d["cases"] for p in ("serial", "cross")],
        ):
            sample = copy.deepcopy(self.training)
            op(sample)
            with self.subTest(op=op.__code__.co_firstlineno), self.assertRaises(ValueError):
                fit_cadence(CFG, sample, self.spec)
        for case in self.training["cases"]:
            case["cross"].update(good_requests=4, tpot_p99_ns=3200000)
        with self.assertRaisesRegex(ValueError, "no measured"):
            fit_cadence(CFG, self.training, self.spec)

    def test_deployment_guards(self):
        plan = fit_cadence(CFG, self.training, self.spec)
        other = dict(plan, runtime_policy="serial")
        with self.assertRaisesRegex(ValueError, "reproduce"):
            validate_deployment(CFG, other)
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            write(bundle/"plan.json", dict(deployment=plan))
            manifest = dict(deployment_version=1, sha256={"plan.json": digest(bundle/"plan.json"),
                            "weights.bin": self.training["weights_sha256"],
                            "ace-gem5": self.training["elf_sha256"]})
            write(bundle/"manifest.json", manifest)
            args = SimpleNamespace(engine="gem5", action="replay", fast_zero_weights=True,
                                   simulator=bundle/"manifest.json", bundle=bundle)
            with self.assertRaisesRegex(ValueError, "training weights"):
                apply_compiled_options(args)
            args.fast_zero_weights = False
            with self.assertRaisesRegex(ValueError, "simulator changed"):
                apply_compiled_options(args)
            manifest["sha256"]["ace-gem5"] = "0"*64
            write(bundle/"manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "bundle changed"):
                apply_compiled_options(args)

    def test_distinct_validation(self):
        test = read(TEST)
        self.assertEqual(len(validate_cohort(CFG, test, self.spec, split="test")), 4)
        with self.assertRaises(ValueError):
            fit_cadence(CFG, dict(test, split="train"), self.spec)
        checked = report.assess(TRAIN, LOCK, TEST)
        self.assertEqual(checked["decision"], read(LOCK))
        self.assertEqual(checked["train"]["paired_epochs"], 152)
        self.assertEqual(test["total_tokens"], 119)
        self.assertNotEqual(test["tokens_sha256"], self.training["tokens_sha256"])
        for case in test["cases"]:
            self.assertEqual(case["serial"]["matrix_ops"], 1304576)
            self.assertEqual(case["cross"]["pim_macs"], 398297088)
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td)/"bad.json"
            write(lock, dict(read(LOCK), k=2))
            with self.assertRaisesRegex(ValueError, "locked"):
                report.assess(TRAIN, lock, TEST)


@unittest.skipUnless(os.getenv("ACE_TEST_P5_CADENCE") == "1", "requires ACE compiler, SDE and O3")
class CadenceIntegration(unittest.TestCase):
    def test_frozen_cli_through_gem5(self):
        """Rebuild the archived P5 runtime without changing the active checkout.

        The default P5 simulator is gem5.fast.p5 beside gem5.fast. Set
        ACE_P5_GEM5 to point to another copy of the exact frozen binary.
        """
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            source = work/"p5"
            files = subprocess.check_output([
                "git", "archive", "--format=tar", P5_REVISION, "include", "runtime",
                "python/ace_compiler", "tools/ace-run", "sim", "tests/framework",
                "tests/cross_request", "experiments/placement/p5_depth28_config.json",
                "experiments/placement/p5_design.json", "experiments/placement/p5_depth28_train.json",
            ], cwd=ROOT)
            with tarfile.open(fileobj=io.BytesIO(files)) as archive:
                archive.extractall(source, filter="data")
            (source/"build").mkdir()
            (source/"build/ace-framework").symlink_to(ROOT/"build/ace-framework", target_is_directory=True)
            frozen = source/"experiments/placement"
            cfg = frozen/"p5_depth28_config.json"
            for path in (TRAIN, DESIGN, HERE/cfg.name):
                self.assertEqual(digest(path), digest(frozen/path.name))
            simulator = Path(os.getenv("ACE_P5_GEM5", GEM5.with_name("gem5.fast.p5"))).resolve()
            tools = read(TRAIN)["tools"]
            self.assertEqual(digest(simulator), tools["gem5.fast"])
            self.assertEqual(digest(source/"sim/se_ace_pim.py"), tools["se"])
            self.assertEqual(digest(OPT), tools["ace-opt"])
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join([str(source/"python"), env.get("PYTHONPATH", "")])
            bundle = work/"bundle_shared_t4"
            def cli(*args):
                subprocess.run([sys.executable, "-B", "-m", "ace_compiler", *map(str, args)],
                               check=True, cwd=source, env=env, stdout=subprocess.DEVNULL)
            cli("fit-cadence", "--config", cfg, "--design", frozen/DESIGN.name, "--training", frozen/TRAIN.name,
                "--out", work/"deployment.json")
            cli("build", "--config", cfg, "--deployment", work/"deployment.json", "--out", bundle)
            self.assertEqual(digest(bundle/"ace-gem5"), read(TRAIN)["elf_sha256"])
            req = [dict(id=1, prompt=[3, 9], max_new_tokens=2),
                   dict(id=2, prompt=[2, 5], max_new_tokens=1)]
            write(work/"batch.json", req)
            write(work/"trace.json", [dict(r, arrival_ns=0) for r in req])
            opts = ["--bundle", bundle, "--use-deployment"]
            cli("run", *opts, "--requests", work/"batch.json", "--verify", "--out", work/"sde")
            cli("replay", *opts, "--requests", work/"trace.json", "--engine", "gem5",
                "--simulator", simulator, "--out", work/"runs"/"short")
            sde, o3 = [read(work/d/"result.json") for d in ("sde", "runs/short")]
            self.assertEqual(o3["simulator_sha256"], tools["gem5.fast"])
            self.assertTrue(sde["verified"])
            self.assertEqual([r["token_ids"] for r in sde["requests"]], [r["token_ids"] for r in o3["requests"]])
            self.assertEqual(o3["policy"], "cross")
            self.assertTrue(o3["memory"]["stable_argv"])
            self.assertEqual(o3["execution"]["paired_steps"], 1)
            self.assertEqual(o3["device"]["detail_counters"]["pimDetailedCommands"], 420)
            self.assertTrue(all(not c["RefreshDeadlineMisses"] for c in o3["device"]["channels"]))


if __name__ == "__main__":
    unittest.main()
