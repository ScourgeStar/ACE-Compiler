"""The same C decision runs in the host probe, the queue and the sliced O3 guest."""
import copy
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from ace_compiler.framework import OPT, ROOT, build, digest, open_bundle, read, write
from ace_compiler.joint import CALIBRATION, JointAudit, budget_ranges, configure, explain, probe
from ace_compiler.tensor_link import _elf
from ace_compiler.unified_plan import plan_digest

FROZEN = ROOT/"experiments/p92/frozen"
CONFIG = ROOT/"models/qwen2.5-7b.json"
FLAGS = dict(placement="shared", fast_runtime=True, tensor_parallel=4, ffn_tensor_parallel=8,
             skip_weights=True, joint_prefill=True)


class Arguments(unittest.TestCase):
    def test_incompatible_builds_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)/"bundle"
            for option in (dict(tensor_parallel=2), dict(ffn_tensor_parallel=4),
                           dict(placement="cpu"), dict(fast_runtime=False),
                           dict(tensor_group_panels=True), dict(tensor_kv_fusion=False),
                           dict(tensor_sw_pipeline=False), dict(tensor_prefetch_dist=8),
                           dict(tensor_l2_bytes=262144), dict(tensor_auto_plan="n0_odd"),
                           dict(tensor_align_apack=True), dict(decode_micro_batch=2),
                           dict(tensor_n_block=0), dict(layer_skew=1), dict(pim_lm_head=True)):
                with self.subTest(option=option), self.assertRaises(ValueError):
                    build(CONFIG, None, out, **(FLAGS | option))
                self.assertFalse(out.exists())

    def test_single_owner_and_hardware_scope(self):
        plan = dict(joint_prefill=dict(sha256="catalog"))
        layout = dict(prefill_threads=8, decode_thread=True, private_l2=True,
                      num_cores=9, pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True)
        configure(layout, plan, "gem5", "cross", "joint", 0)
        self.assertEqual(layout["joint_catalog_sha256"], "catalog")
        for option in (dict(prefill_threads=4), dict(private_l2=False), dict(pim_phase_aware=False),
                       dict(tpot_slo_ns=123), dict(scheduler_policy="compiler-profile"),
                       dict(pim_quantum_divisor=2), dict(pim_dual_row_buffer=True),
                       dict(num_cores=8), dict(pim_cacheable_io=False), dict(decode_batch=65)):
            with self.subTest(option=option), self.assertRaises(ValueError):
                configure(layout | option, plan, "gem5", "cross", "joint", 0)
        for mode, policy, budget in (("serial", "joint", 0), ("cross", None, 1),
                                     ("adaptive", "tf", 0), ("cross", "joint", -1),
                                     ("cross", "joint", True), ("cross", "tf", 2**32)):
            with self.assertRaises(ValueError):
                configure(layout, plan, "sde", mode, policy, budget)
        with self.assertRaises(ValueError):
            configure(layout, {}, "sde", "cross", "joint", 0)


@unittest.skipUnless(shutil.which("gcc"), "requires a C11 compiler")
class HostPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.b = Path(cls.temp.name)
        cls.frozen = read(FROZEN/"freeze.json")
        cls.w = cls.frozen["transfer"]
        cls.flags = ["-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                     "-I", ROOT/"include", "-I", FROZEN, ROOT/"tools/ace-run/joint_probe.c"]
        subprocess.run(["gcc", "-std=c11", *cls.flags, "-o", cls.b/"ace-joint-probe"], check=True)

    def test_frozen_primary_and_protection_decisions(self):
        for policy, kernel in (("joint", 0), ("sequential", 1)):
            scores = probe(self.b, policy, [self.w, self.frozen["protection_check"]])
            self.assertEqual(scores, self.frozen["predictions"][policy])
            primary, bound = scores
            self.assertEqual(primary["solo_kernel"], 1)
            self.assertEqual((primary["selected"]["kernel"], primary["selected"]["mode"]), (kernel, 1))
            self.assertEqual((bound["selected"]["kernel"], bound["selected"]["mode"]), (1, 0))
            self.assertEqual([p["feasible"] for p in bound["options"]], [1, 0, 1, 0])
            self.assertFalse(bound["fallback"])
        self.assertEqual(self.frozen["predictions"]["joint"][0]["options"],
                         self.frozen["predictions"]["sequential"][0]["options"])

    @unittest.skipUnless(shutil.which("g++"), "requires C++20")
    def test_cpp20_policy_matches_c11(self):
        other = self.b/"cpp"
        other.mkdir()
        subprocess.run(["g++", "-std=c++20", *self.flags, "-o", other/"ace-joint-probe"], check=True)
        ws = [self.w, dict(self.w, pos=128), dict(self.w, rows=64, budget_us=1)]
        self.assertEqual(probe(other, "joint", ws), probe(self.b, "joint", ws))

    def test_gate_boundary_solo_and_infeasible(self):
        before, after, solo, decode, fail = probe(self.b, "joint", [
            dict(self.w, pos=127), dict(self.w, pos=128),
            dict(self.w, d_layers=0, batch=0, kv_sum=0),
            dict(self.w, p_layers=0, rows=0, pos=0), dict(self.w, pos=128, budget_us=1)])
        self.assertEqual([len(r["options"]) for r in (before, after, solo, decode)], [4, 6, 2, 2])
        self.assertFalse(any(p["mode"] == 2 for p in before["options"]))
        self.assertEqual(len({(p["kernel"], p["mode"]) for p in after["options"]}), 6)
        self.assertEqual(solo["selected"]["kernel"], 1)
        self.assertEqual(solo["selected"]["decode_us"], 0)
        self.assertEqual(decode["selected"]["decode_us"], decode["selected"]["roi_us"])
        self.assertEqual((fail["fallback"], fail["selected"]["mode"], fail["selected"]["feasible"]),
                         (1, 0, 0))
        self.assertFalse(any(p["feasible"] for p in fail["options"]))

    def test_integer_budget_ranges_follow_the_c_selector(self):
        for policy, threshold in (("joint", 55967), ("sequential", 57054)):
            options = self.frozen["predictions"][policy][0]["options"]
            intervals = budget_ranges(self.b, policy, self.w, options)
            self.assertEqual([r["min_us"] for r in intervals], [1, 46802, threshold])
            self.assertEqual([r["max_us"] for r in intervals], [46801, threshold-1, 2**32-1])
            self.assertEqual([r["fallback"] for r in intervals], [True, False, False])
            self.assertEqual([r["mode"] for r in intervals], ["serial", "serial", "immediate"])
            # Every interval includes both endpoints, including the largest valid uint32.
            for item in intervals:
                points = [dict(self.w, budget_us=item[k]) for k in ("min_us", "max_us")]
                for d in probe(self.b, policy, points):
                    self.assertEqual(bool(d["fallback"]), item["fallback"])
                    self.assertEqual(("TF", "TFP")[d["selected"]["kernel"]], item["kernel"])
                    self.assertEqual(bool(d["selected"]["feasible"]), item["feasible"])

    def test_mechanism_and_restricted_actions(self):
        # Removing the marginal contention terms makes the solo winner win
        # here. This exercises the scores, independent of code IDs and policy labels.
        src = self.b/"mechanism.c"
        src.write_text('#include "joint_catalog.h"\n' + """
int main(void) {
    ace_joint_catalog_t c = ace_joint_catalog;
    ace_joint_window_t w = {13, 64, 4, 28, 2, 2562, 0};
    ace_joint_decision_t d;
    c.variants[0].service[0].lost_service = c.variants[1].service[0].lost_service;
    c.variants[1].service[0].decode_loss = 0;
    if (ace_joint_decide(&c, ACE_JOINT_SEARCH, &w, &d) ||
        d.selected.kernel != ACE_KERNEL_TFP || d.selected.mode != ACE_EXEC_CROSS_IMMEDIATE) return 1;
    c.variants[1].service[0].lost_service = 1;
    return !ace_joint_decide(&c, ACE_JOINT_SEARCH, &w, &d);
}
""")
        subprocess.run(["gcc", "-std=c11", *self.flags[:-1], src, "-o", self.b/"mechanism"], check=True)
        subprocess.run([self.b/"mechanism"], check=True)
        for policy, k in (("tf", 0), ("tfp", 1)):
            for r in probe(self.b, policy, [self.w, dict(self.w, budget_us=1)]):
                self.assertEqual(r["selected"]["kernel"], k)

    def test_invalid_windows(self):
        for w in (dict(rows=0), dict(p_layers=29), dict(rows=65), dict(batch=0),
                  dict(kv_sum=1), dict(budget_us=-1), dict(batch=65), dict(d_layers=0),
                  dict(p_layers=0, d_layers=0, rows=0, batch=0, kv_sum=0)):
            with self.subTest(w=w), self.assertRaises(ValueError):
                probe(self.b, "joint", [self.w | w])

    def test_reject_inconsistent_guest_journal(self):
        from types import SimpleNamespace
        d = probe(self.b, "joint", [self.w])[0]
        record = {k: v for k, v in d.items() if k != "options"}
        record.update(count=4, window=self.w, dispatched=0, bound_layers=4, actual_mode=1,
                      selector_ticks=10, decode_end_ticks=80)
        layout = dict(joint_policy="joint", joint_catalog_sha256=d["catalog"], decode_budget_us=0)
        plan = dict(joint_prefill=dict(sha256=d["catalog"]), layers=28)

        def check(r):
            audit = JointAudit(self.b, plan, layout, 0, dict(joint=[r]), 1)
            audit.epoch(SimpleNamespace(), 13, 64, 24, 28, [1, 2], 2562)
            audit.finish()
        check(record)
        for patch in (dict(window=dict(self.w, pos=65)), dict(bound_layers=3), dict(dispatched=1),
                      dict(fallback=1), dict(profile="stale"), dict(actual_mode=2),
                      dict(selector_ticks=81), dict(selector_ticks=0), dict(decode_end_ticks=True),
                      dict(selected=dict(d["selected"], kernel=False)), dict(selected={}),
                      dict(selected=dict(d["selected"], roi_us=1.0)),
                      dict(selected=dict(d["selected"], kernel=1), dispatched=1)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check(record | patch)
        with self.assertRaises(ValueError):
            JointAudit(self.b, plan, layout, 0, dict(joint=[]), 1)
        with self.assertRaises(ValueError):
            JointAudit(self.b, plan, layout, 0, dict(joint=[record]), 1).finish()


@unittest.skipUnless(OPT.is_file() and os.getenv("ACE_MLIR_TRANSLATE") and os.getenv("ACE_LLC"),
                     "requires built ace-opt, MLIR and LLVM")
class DualBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.b = Path(cls.temp.name)/"dual"
        build(CONFIG, None, cls.b, **FLAGS)
        cls.cfg, cls.plan, cls.manifest = open_bundle(cls.b)

    def test_calibrated_receipts_and_symbols(self):
        c = self.plan["joint_prefill"]
        self.assertEqual(c["sha256"], plan_digest(c))
        self.assertEqual(c["calibration_sha256"], digest(CALIBRATION))
        self.assertNotEqual(c["kernels"][0]["profile_sha256"], c["kernels"][1]["profile_sha256"])
        self.assertEqual(c["tf_plan"]["tensor_auto_plan"], self.plan["tensor_auto_plan"])
        for k, variant in enumerate((c["tf_plan"], self.plan)):
            self.assertEqual(variant["tensor_lowering"]["verified_projections"], 27)
            for bucket in variant["stage_profile"]["buckets"]:
                for stage in bucket["stages"].values():
                    for v in stage.get("projections", {}).values():
                        self.assertIs(v["pipeline"]["enabled"], bool(k))
                        self.assertEqual(v["pipeline"]["distance"], 16*k)
        for name in ("ace-sde", "ace-gem5"):
            symbols = _elf(self.b/name, relocatable=False)[0]
            self.assertEqual(sum(k.startswith("tensor_m") for k in symbols), 54)
        self.assertFalse((self.b/"tf/weights.bin").exists())
        self.assertFalse((self.b/"tf/model.o").exists())
        frozen = read(FROZEN/"freeze.json")
        self.assertEqual(probe(self.b, "joint", [frozen["transfer"]])[0]["selected"],
                         frozen["predictions"]["joint"][0]["selected"])

    def test_explain_reports_physical_functions_and_budget(self):
        q = explain(self.b, 13, 64, 4, 28, [1024, 1536])
        self.assertEqual(q["decode"]["commands"], 644)
        self.assertEqual(q["inputs"]["kv_sum"], 2562)
        self.assertEqual(q["padded_rows"], 16)
        self.assertEqual(q["decisions"]["joint"]["kernel"], "TF")
        self.assertEqual(q["decisions"]["sequential"]["kernel"], "TFP")
        self.assertEqual(len(q["candidates"]), 4)
        tf = q["variants"]["TF"]
        self.assertEqual(set(tf["functions"]), {f"tensor_m16_tf_{s}_proj"
                                                 for s in ("qkv", "gate_up", "o", "down")})
        self.assertEqual(len(tf["worker_barriers_per_layer"]), 5)
        self.assertEqual(tf["window_instructions"], read(FROZEN/"freeze.json")["expected"]["ace"]["totals"])
        self.assertGreater(tf["predicted_solo_prefill_us"], q["variants"]["TFP"]["predicted_solo_prefill_us"])
        self.assertAlmostEqual(tf["solo_ffn_us_per_layer"], 7891.456)
        q = explain(self.b, 64, 128, 4, 28, [1024, 1536], 1)
        self.assertEqual(len(q["candidates"]), 6)
        self.assertEqual(len(q["variants"]["TFP"]["worker_barriers_per_layer"]), 6)
        self.assertIn("tensor_m32_qkv_proj", q["variants"]["TFP"]["functions"])
        self.assertIn("tensor_m64_down_proj", q["variants"]["TFP"]["functions"])
        self.assertTrue(all(v["mode"] == "serial" and v["fallback"] and not v["feasible"]
                            for v in q["decisions"].values()))
        for args in ((0, 0, 1, 1, [1]), (1, 131072, 1, 1, [1]), (1, 0, 1, 1, [131072]),
                     (16, 0, 4, 28, []), (16, 0, 4, 29, [1])):
            with self.assertRaises(ValueError):
                explain(self.b, *args)

    def test_rebuilt_manifest_cannot_hide_divergent_profile(self):
        for key in ("service", "pipeline", "fusion"):
            plan = copy.deepcopy(self.plan)
            c = plan["joint_prefill"]
            child = c["tf_plan"]
            if key == "service":
                c["kernels"][0]["service"][0]["work_per_us"] *= 1.01
            elif key == "pipeline":
                child["stage_profile"]["buckets"][0]["stages"]["ffn"]["projections"][
                    "gate_up"]["pipeline"]["distance"] = 16
            else:
                child["compiler_plan"]["prefill"]["fusion"]["sibling_shared_apack"] = False
                child["compiler_plan"]["sha256"] = plan_digest(child["compiler_plan"])
            c["sha256"] = plan_digest(c)
            manifest = copy.deepcopy(self.manifest)
            try:
                write(self.b/"plan.json", plan)
                manifest["sha256"]["plan.json"] = digest(self.b/"plan.json")
                write(self.b/"manifest.json", manifest)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    open_bundle(self.b)
            finally:
                write(self.b/"plan.json", self.plan)
                write(self.b/"manifest.json", self.manifest)
        open_bundle(self.b)

    def test_header_object_probe_and_bound_guest(self):
        for name in ("tf/tensor_kernels.h", "tf/stage_profile.h", "tf/tensor_m16.o",
                     "joint_catalog.h", "ace-joint-probe", "ace-gem5"):
            path = self.b/name
            saved = path.read_bytes()
            try:
                data = bytearray(saved)
                at = -1
                if name == "ace-gem5":
                    body = _elf(path, relocatable=False)[0]["tensor_m16_tf_qkv_proj"][1]
                    at = saved.index(body)
                data[at] ^= 1
                path.write_bytes(data)
                if name in ("ace-gem5", "joint_catalog.h"):
                    manifest = copy.deepcopy(self.manifest)
                    manifest["sha256"][name] = digest(path)
                    write(self.b/"manifest.json", manifest)
                with self.subTest(artifact=name), self.assertRaises(ValueError):
                    open_bundle(self.b)
            finally:
                path.write_bytes(saved)
                write(self.b/"manifest.json", self.manifest)
        open_bundle(self.b)


if __name__ == "__main__":
    unittest.main()
