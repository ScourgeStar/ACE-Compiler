"""Model-entry and replay regression tests for the four-pair ACE/DDR-PIM target."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "experiments/p94"), str(ROOT / "experiments/p96")]

from ace_compiler.framework import build, digest, open_bundle, read, resolve_launch, run
from ace_compiler.p94_coopt import DEFAULT_OPT, QWEN7B_CFG
from ace_compiler.paired_gqa import DEFAULT_POLICY, gem5_options, paired_work
from ace_compiler.replay import replay
from ace_compiler.service import Session
from ace_compiler.tensor_audit import verify_tensor
from ace_compiler.tensor_counters import core_counts
from ace_compiler.tensor_schedule import explain_tensor_plan
from compare_same_hardware import machine_digest
from run_p95_unified_eval import WINDOWS, POLICIES, check_frozen_runs, summarize_locked


OPT = Path(os.environ.get("ACE_OPT", DEFAULT_OPT))
TINY = dict(QWEN7B_CFG, model_type="qwen2", model_name="tp8-nonzero", num_hidden_layers=2,
            hidden_size=256, intermediate_size=1024, num_attention_heads=4, head_dim=64,
            vocab_size=128, max_position_embeddings=256)
REQUESTS = [dict(id=1, prompt=[2, 4, 6, 8, 10], max_new_tokens=3),
            dict(id=2, prompt=list(range(23)), max_new_tokens=2),
            dict(id=3, prompt=list(range(67)), max_new_tokens=2)]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class Contract(unittest.TestCase):
    def test_balanced_tp8_is_a_physical_plan(self):
        for policy, k in (("lru", 1792), (DEFAULT_POLICY, 3584)):
            spec = explain_tensor_plan(QWEN7B_CFG, 8, l2_streaming_policy=policy)
            self.assertEqual(spec["prefill_threads"], 8)
            m64 = spec["buckets"][-1]
            self.assertEqual(m64["projections"]["qkv"]["local_n"], 576)
            self.assertEqual(m64["projections"]["qkv"]["k_block"], 3584)
            self.assertEqual(m64["projections"]["gate_up_swiglu"]["k_block"], k)
            self.assertEqual(m64["tail_calls_per_split_layer"], 40)
        with self.assertRaises(ValueError):
            explain_tensor_plan(QWEN7B_CFG, 8, prefill_threads=4)
        with self.assertRaises(ValueError):
            explain_tensor_plan(dict(TINY, intermediate_size=768), 8)

    def test_cli_alias_and_memory_plan_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            dump(path / "model.json", TINY)
            dump(path / "requests.json", REQUESTS)

            def cli(action, *args):
                return subprocess.run([sys.executable, "-B", "-m", "ace_compiler", action, "--config",
                                       path / "model.json", "--paired-gqa-tp8", *args],
                                      env=dict(os.environ, PYTHONPATH=str(ROOT / "python")), cwd=ROOT,
                                      text=True, capture_output=True)

            explain = cli("tensor-plan", "--valid-rows", "13")
            self.assertEqual(explain.returncode, 0, explain.stderr)
            self.assertEqual(json.loads(explain.stdout)["buckets"][0]["padded_m"], 16)
            mem = cli("memory-plan", "--requests", path / "requests.json", "--placement", "shared",
                      "--fast-runtime")
            self.assertEqual(mem.returncode, 0, mem.stderr)
            self.assertEqual(json.loads(mem.stdout)["prefill_grid"], "1x8")
            self.assertEqual(cli("tensor-plan", "--tensor-parallel", "4").returncode, 2)

    def test_conflicts_fail_before_codegen(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dump(base / "model.json", TINY)
            for option in (dict(placement="full"), dict(fast_runtime=False), dict(joint_prefill=True),
                           dict(ffn_tensor_parallel=4), dict(paired_gqa_tp8=False), dict(decode_micro_batch=2),
                           dict(tensor_l2_bytes=1048576), dict(l2_streaming_policy="unknown"),
                           dict(tensor_kv_fusion=False), dict(tensor_sw_pipeline=False)):
                with self.subTest(**option), self.assertRaises(ValueError):
                    opts = dict(placement="shared", fast_runtime=True, tensor_parallel=8)
                    build(base / "model.json", None, base / "bundle", OPT, **{**opts, **option})
                self.assertFalse((base / "bundle").exists())

    def test_locked_machine(self):
        plan = {"paired_gqa_lowering": {}}
        defaults = [None] * 7 + [0, False, False]
        self.assertEqual(resolve_launch(plan, "gem5", *defaults), (8, True, 9, True, True, 8, True))
        self.assertEqual(resolve_launch({}, "gem5", *defaults), (1, False, 1, False, False, 2, False))
        for i, bad in enumerate((4, False, 8, False, False, 2, False, 200, True, True)):
            actual = defaults.copy()
            actual[i] = bad
            with self.subTest(index=i), self.assertRaises(ValueError):
                resolve_launch(plan, "gem5", *actual)
        layout = dict(tensor_l2_bytes=524288, private_l2=True, num_cores=9, decode_thread=True,
                      prefill_threads=8, pim_channels=4, memory_map="shared_ddr", pim_detail=True,
                      pim_cacheable_io=True, pim_quantum_divisor=8)
        self.assertIn("--l2-hint-brrip", gem5_options(dict(layout, l2_streaming_policy=DEFAULT_POLICY)))
        self.assertNotIn("--l2-hint-brrip", gem5_options(dict(layout, l2_streaming_policy="lru")))

    def test_split_is_not_a_steal(self):
        buckets = [dict(padded_m=m, split=int(m == 64), tail_calls=[5 if m == 64 else 0] * 8)
                   for m in (16, 32, 64)]
        g = dict(events=[[0, 1, 0, 64]], layer_ranges=[[24, 28]], tp8_stolen=0, tp8_buckets=buckets)
        self.assertEqual(paired_work(g, 2368)["callbacks"], 29)
        buckets[-1]["tail_calls"][:2] = [0, 10]
        with self.assertRaisesRegex(ValueError, "transfer"):
            paired_work(g, 2368)
        g["tp8_stolen"] = 5
        self.assertEqual(paired_work(g, 2368)["row_tail_delta"], [-320, 320] + [0] * 6)
        buckets[-1]["tail_calls"][2] += 1
        with self.assertRaisesRegex(ValueError, "tail work"):
            paired_work(g, 2368)

    def test_commit_counter_aliases(self):
        old, new = "commitStats0.committedInstType", "commit.committedInstType_0"
        rows = "".join(f"board.processor.cores{i}.core.{old}::MatrixOP {i+2} 1%\n" for i in range(2))
        mirror = rows.replace(old, new)
        for block in (rows, mirror, rows + mirror):
            self.assertEqual(core_counts(block, "MatrixOP", 2), [2, 3])
        for bad in (rows + rows, rows + mirror.replace(" 3 ", " 4 "), mirror.splitlines()[0]):
            with self.assertRaises(ValueError):
                core_counts(bad, "MatrixOP", 2)


class Archive(unittest.TestCase):
    def test_empty_and_incomplete_are_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                check_frozen_runs(p)
            for incomplete in ([], [{}, {}]):
                dump(p / "calib_cases.json", incomplete)
                with self.assertRaisesRegex(ValueError, "3 distinct"):
                    check_frozen_runs(p)

    def test_missing_or_extra_run_rejected_before_scoring(self):
        from run_p95_unified_eval import _read_cases
        cases = [dict(index=i, name=f"probe-{i}") for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp, patch(_read_cases.__module__ + "._read_cases",
                                                         return_value=cases):
            base = Path(tmp)
            for i in (0, 1, 3):
                path = base / "calib_runs" / f"{i:02d}_probe-{i}"
                path.mkdir(parents=True)
                dump(path / "summary.json", {})
            with self.assertRaisesRegex(ValueError, "missing=.*probe-2.*extra=.*probe-3"):
                check_frozen_runs(base)

    def test_policy_totals_from_ticks_without_cross_platform_baseline(self):
        records = [dict(window=w, policy=p, roi_ticks=1000000499+i, roi_ms=1.0,
                        apriori_k1=0, qos0_layers=4, qos1_layers=0, prefill_ms=1, decode_ms=1)
                   for w, *_ in WINDOWS for i, (p, _) in enumerate(POLICIES)]
        s = summarize_locked(records)
        self.assertEqual(s["suite_totals"]["roi_ticks"]["Fixed_QoS0"], 4000001996)
        self.assertEqual(s["suite_totals"]["total_Fixed_QoS0_ms"], 4.000001996)
        self.assertNotIn("B0_cross_ms", s["window_summaries"][WINDOWS[0][0]])
        for bad in (records[:-1], records[:-1] + [records[0]]):
            with self.assertRaises(ValueError):
                summarize_locked(bad)

    def test_hardware_comparison_excludes_only_workload_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_text("cmd=old\ncwd=old\nfetchWidth=12\n")
            b.write_text("cmd=new\ncwd=new\nfetchWidth=12\n")
            self.assertEqual(machine_digest(a), machine_digest(b))
            b.write_text("cmd=new\ncwd=new\nfetchWidth=8\n")
            self.assertNotEqual(machine_digest(a), machine_digest(b))


@unittest.skipUnless(OPT.is_file() and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC")
                     and shutil.which(os.getenv("ACE_X86_CC", "gcc")), "requires ACE compiler and LLVM")
class ModelBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = p = Path(tmp.name)
        cls.bundle = p / "bundle"
        dump(p / "config.json", TINY)
        dump(p / "requests.json", REQUESTS)
        subprocess.run([sys.executable, "-B", "-m", "ace_compiler", "build", "--config", p / "config.json",
                        "--ace-opt", OPT, "--fast-runtime", "--placement", "shared",
                        "--tensor-parallel", "8", "--out", cls.bundle], check=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "python")))

    def test_physical_code_and_plan(self):
        cfg, plan, manifest = open_bundle(self.bundle)
        self.assertEqual(manifest["paired_gqa_version"], 1)
        self.assertEqual(plan["compiler_plan"]["sha256"], explain_tensor_plan(cfg, 8)["compiler_plan_sha256"])
        self.assertEqual(verify_tensor(self.bundle)["linked"]["functions_per_binary"], 36)
        self.assertNotIn("gate_up_swiglu_c512", plan["paired_gqa_lowering"]["profiles"]["64"])
        self.assertEqual(plan["paired_gqa_lowering"]["profiles"]["64"]["down"]["k_block"], 128)

    def test_reject_rewritten_targets_and_artifacts(self):
        path = self.base / "broken"
        shutil.copytree(self.bundle, path)
        manifest = read(path / "manifest.json")
        plan = read(path / "plan.json")
        for key in ("compile_target", "paired_gqa_lowering"):
            bad = deepcopy(plan)
            if key == "compile_target":
                bad[key]["l2_streaming_policy"] = "lru"
            else:
                bad[key]["profiles"]["16"]["qkv"]["k_block"] //= 2
            dump(path / "plan.json", bad)
            manifest["sha256"]["plan.json"] = digest(path / "plan.json")
            dump(path / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "cannot reproduce"):
                open_bundle(path)
        shutil.copy(self.bundle / "plan.json", path)
        shutil.copy(self.bundle / "manifest.json", path)
        shutil.copy(path / "tensor_m16.o", path / "tensor_m32.o")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            open_bundle(path)
        m = read(path / "manifest.json")
        m["sha256"]["tensor_m32.o"] = digest(path / "tensor_m32.o")
        dump(path / "manifest.json", m)
        with self.assertRaisesRegex(ValueError, "sibling kernels|unexpected paired FFN"):
            open_bundle(path)

    def test_mlir_schedule_and_tail_stride_are_checked_semantically(self):
        for old, new, message in (("ace.k_accum_split = true", "ace.k_accum_split = false", "parity"),
                                  ("n_stride = 128 : i32", "n_stride = 64 : i32", "stride")):
            with self.subTest(old=old), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "changed"
                shutil.copytree(self.bundle, p)
                manifest = read(p / "manifest.json")
                ir = p / "tensor_m16.opt.mlir"
                code = ir.read_text()
                self.assertIn(old, code)
                ir.write_text(code.replace(old, new, 1))
                manifest["sha256"][ir.name] = digest(ir)
                dump(p / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, message):
                    open_bundle(p)

    @unittest.skipUnless(os.getenv("ACE_SDE"), "requires SDE")
    def test_nonzero_run_replay_live(self):
        with patch.dict(os.environ, ACE_TEST_RANK_TELEMETRY="0x01FF0000000000FF"):
            out = self.base / "run"
            r = run(self.bundle, self.base / "requests.json", out, verify=True, decode_batch=2)
            self.assertTrue(r["verified"] and r["reference"]["greedy_match"])
            self.assertGreater(r["execution"]["paired_steps"], 0)
            self.assertGreaterEqual(r["execution"]["tp8_stolen"], 2 * r["execution"]["prefill_layers"])
            self.assertEqual([b["split"] for b in r["execution"]["tp8_buckets"]], [4, 2, 2])
            audit = verify_tensor(self.bundle, out / "result.json")
            self.assertEqual(audit["execution"]["expected_prefill"]["callbacks"], r["execution"]["plan_callbacks"])
            rows = REQUESTS[:2]
            dump(self.base / "arrivals.json", [dict(q, arrival_ns=0) for q in rows])
            t = replay(self.bundle, self.base / "arrivals.json", self.base / "replay", engine="sde",
                       decode_batch=2, prefill_slice_layers=1)
            with Session(self.bundle, self.base / "live", engine="sde", decode_batch=2, prefill_slice_layers=1) as session:
                session.submit(rows)
                session.drain()
                live = session.run()
            for report in (t, live):
                self.assertEqual([q["token_ids"] for q in r["requests"][:2]],
                                 [q["token_ids"] for q in report["requests"]])
