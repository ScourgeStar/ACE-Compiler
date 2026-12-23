"""The P6.1 guest is pinned to its own 4-layer TP4 training fixture."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/"experiments/placement"
sys.path[:0] = [str(ROOT/"python"), str(HERE)]
from ace_compiler.cadence import fit_cadence
from ace_compiler.framework import digest, read, write
from p61_cadence import CFG, check, design, fingerprint, workload


class CurrentCadence(unittest.TestCase):
    def test_locked_train_only(self):
        check(HERE)
        train, test = [read(HERE/f"p61_{split}.json") for split in ("train", "test")]
        choice = fit_cadence(CFG, train, design())
        self.assertEqual((choice["prefill_slice_layers"], choice["decode_batch"]), (2, 2))
        with self.assertRaises(ValueError):
            fit_cadence(CFG, test, design())
        self.assertEqual(len({r[m]["receipt_sha256"] for d in (train, test)
                              for r in d["cases"] for m in ("serial", "cross")}), 16)

    @unittest.skipUnless(os.getenv("ACE_TEST_P6_RUNTIME") == "1", "requires compiler, SDE and O3")
    def test_current_cli_reproduces_held_out_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            def cli(*args):
                subprocess.run([sys.executable, "-B", "-m", "ace_compiler", *map(str, args)],
                               check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            cfg = HERE/"p61_config.json"
            train = HERE/"p61_train.json"
            held = read(HERE/"p61_test.json")
            target = next(c for c in held["cases"] if (c["k"], c["batch"]) == (2, 2))["cross"]
            b = p/"bundle_shared_t4"
            cli("fit-cadence", "--config", cfg, "--design", HERE/"p61_design.json",
                "--training", train, "--out", p/"plan")
            cli("build", "--config", cfg, "--deployment", p/"plan", "--out", b)
            self.assertEqual(digest(b/"ace-gem5"), held["elf_sha256"])
            self.assertEqual(digest(b/"weights.bin"), held["weights_sha256"])
            opts = ("--bundle", b, "--use-deployment")
            trace = workload("test")
            write(p/"trace", trace)
            write(p/"batch", [{k:v for k,v in r.items() if k != "arrival_ns"} for r in trace])
            self.assertEqual(digest(p/"trace"), held["workload_sha256"])
            cli("run", *opts, "--requests", p/"batch", "--verify", "--out", p/"sde")
            out = p/"runs/test-k2-b2-cross"
            cli("replay", *opts, "--requests", p/"trace", "--engine", "gem5", "--out", out)
            sde, o3 = read(p/"sde/result.json"), read(out/"result.json")
            self.assertTrue(sde["verified"])
            for run in (sde, o3):
                self.assertEqual(fingerprint([r["token_ids"] for r in run["requests"]]), held["tokens_sha256"])
                self.assertEqual(run["policy"], "cross")
                self.assertEqual(run["execution"]["commands"], target["commands"])
            self.assertTrue(o3["memory"]["stable_argv"])
            self.assertEqual(o3["simulator_sha256"], held["tools"]["gem5.fast"])
            self.assertEqual(o3["metrics"]["elapsed_ns"], target["elapsed_ns"])
            self.assertEqual(o3["device"]["pim_macs"], target["pim_macs"])
            self.assertEqual(o3["device"]["matrix_ops"], target["matrix_ops"])
            self.assertFalse(any(c["RefreshDeadlineMisses"] for c in o3["device"]["channels"]))


if __name__ == "__main__":
    unittest.main()
