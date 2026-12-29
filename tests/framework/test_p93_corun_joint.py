"""Offline and host-policy tests for P93 (balanced Kb + dual CORUN4/SOLO8 + 2A/2B gating)."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ace_compiler.auto_plan import plan_tensor_projections
from ace_compiler.corun_joint import (CALIBRATION, KERNELS, MODES, POLICIES, CorunAudit,
                                      budget_ranges, probe)
from ace_compiler.dispatch import DispatchAudit
from ace_compiler.framework import ROOT, build, read

PROBE_CPP = r"""
#include <cstdio>
#include <cinttypes>
#include "corun_catalog.h"
int main() {
    ace_corun_window_t w;
    unsigned policy;
    while (std::scanf("%u %u %u %u %u %u %" SCNu64 " %u",
                      &policy, &w.rows, &w.pos, &w.p_layers,
                      &w.d_layers, &w.batch, &w.kv_sum, &w.budget_us) == 8) {
        ace_corun_decision_t d;
        if (ace_corun_decide(&ace_corun_catalog, policy, &w, &d)) return 2;
        std::printf("%u %u %u %u %u %u %.12g %.12g\n",
                    d.selected.kernel, d.selected.mode, d.selected.k_ovlp,
                    d.selected.handover, d.selected.feasible, d.fallback,
                    d.selected.roi_us, d.selected.decode_us);
    }
    return 0;
}
"""

SYNTHETIC_CATALOG_H = r"""#pragma once
#include "ace/Runtime/ace_corun_policy.h"
static const ace_compiled_model_profile_t test_prof_corun4 = {
    3u, 3584u, 18944u, 28u, 4u, 128u, 28u, 15u, 15u, {
        { 16u, 4u, 4u, 1u, 1u, 1u, {
            {0,0,0,0,1792u,2u,4u,1u,0,0,0,896u,1u,1u, 33000000.0},
            {0,0,0,0,16u,1u,4u,1u,0,0,0,128u,1u,0u, 0.0},
            {0,0,0,0,896u,1u,4u,1u,0,0,0,3584u,1u,1u, 26000000.0},
            {0,0,0,0,1216u,3u,4u,1u,0,0,0,4736u,1u,1u, 420000000.0}
        } },
        { 32u, 4u, 4u, 1u, 1u, 1u, {
            {0,0,0,0,1792u,2u,4u,1u,0,0,0,896u,1u,1u, 34000000.0},
            {0,0,0,0,32u,1u,4u,1u,0,0,0,128u,1u,0u, 0.0},
            {0,0,0,0,896u,1u,4u,1u,0,0,0,3584u,1u,1u, 26500000.0},
            {0,0,0,0,928u,4u,4u,1u,0,0,0,4736u,1u,1u, 440000000.0}
        } },
        { 64u, 4u, 4u, 1u, 1u, 1u, {
            {0,0,0,0,1152u,4u,4u,1u,0,0,0,896u,1u,1u, 36000000.0},
            {0,0,0,0,64u,1u,4u,1u,0,0,0,128u,1u,0u, 0.0},
            {0,0,0,0,896u,1u,4u,1u,0,0,0,3584u,1u,1u, 27500000.0},
            {0,0,0,0,800u,5u,4u,1u,0,0,0,256u,19u,19u, 470000000.0}
        } }
    },
    { 411041792ULL, 2048ULL, 7u, 8u, 0u }
};
static const ace_compiled_model_profile_t test_prof_solo8 = {
    3u, 3584u, 18944u, 28u, 4u, 128u, 28u, 15u, 15u, {
        { 16u, 4u, 8u, 1u, 1u, 1u, {
            {0,0,0,0,1792u,2u,4u,1u,0,0,0,896u,1u,1u, 33000000.0},
            {0,0,0,0,16u,1u,4u,1u,0,0,0,128u,1u,0u, 0.0},
            {0,0,0,0,896u,1u,4u,1u,0,0,0,3584u,1u,1u, 26000000.0},
            {0,0,0,0,1792u,2u,8u,1u,0,0,0,2368u,1u,1u, 415000000.0}
        } },
        { 32u, 4u, 8u, 2u, 1u, 0u, {
            {0,0,0,0,1792u,2u,8u,2u,0,0,0,896u,1u,1u, 66000000.0},
            {0,0,0,0,16u,1u,8u,2u,0,0,0,128u,1u,0u, 0.0},
            {0,0,0,0,896u,1u,8u,2u,0,0,0,3584u,1u,1u, 52000000.0},
            {0,0,0,0,1216u,3u,8u,1u,0,0,0,2368u,1u,1u, 430000000.0}
        } },
        { 64u, 4u, 8u, 2u, 1u, 0u, {
            {0,0,0,0,1792u,2u,8u,2u,0,0,0,896u,1u,1u, 68000000.0},
            {0,0,0,0,32u,1u,8u,2u,0,0,0,128u,1u,0u, 0.0},
            {0,0,0,0,896u,1u,8u,2u,0,0,0,3584u,1u,1u, 53000000.0},
            {0,0,0,0,928u,4u,8u,1u,0,0,0,2368u,1u,1u, 455000000.0}
        } }
    },
    { 411041792ULL, 2048ULL, 7u, 8u, 0u }
};
static const ace_corun_catalog_t ace_corun_catalog = {
    "synthetic_catalog_sha256",
    1.124,
    0.01626118340175272, {
    { &test_prof_corun4, "prof_corun4_sha", {
        { 33000.0, 32000.0, 0.35, 0.065 },
        { 31000.0, 30000.0, 0.36, 0.070 },
        { 28000.0, 27000.0, 0.38, 0.075 },
    } },
    { &test_prof_solo8, "prof_solo8_sha", {
        { 53500.0, 56000.0, 0.59, 0.190 },
        { 51000.0, 52000.0, 0.60, 0.195 },
        { 46000.0, 48000.0, 0.61, 0.200 },
    } },
    }
};
"""


class BalancedAutoPlanTests(unittest.TestCase):
    def test_balanced_quantizes_m16_without_tiny_tail(self):
        cfg = read(ROOT / "models/qwen2.5-7b.json")
        solo8 = plan_tensor_projections(cfg, 4, 8, mode="balanced")
        corun4 = plan_tensor_projections(cfg, 4, 4, mode="balanced")
        auto_legacy = plan_tensor_projections(cfg, 4, 8, mode="auto")
        # Legacy auto stays untouched at 3008 for P87/P92 reproducibility.
        self.assertEqual(auto_legacy["by_local_m"]["16"]["gate"]["k_block"], 3008)
        # Balanced mode splits M16 K=3584 into 2 equal 1792 blocks on SOLO8 (zero K-tail).
        g8 = solo8["by_local_m"]["16"]["gate"]
        self.assertEqual(g8["k_block"], 1792)
        self.assertEqual(g8["k_splits"], 2)
        self.assertEqual(3584 % g8["k_block"], 0)
        # On CORUN4 (TP4/FFN4), M16 gate (K=3584) and down (K=4736) both get exact 2-way equal splits!
        g4 = corun4["by_local_m"]["16"]["gate"]
        d4 = corun4["by_local_m"]["16"]["down"]
        self.assertEqual(g4["k_splits"], 2)
        self.assertEqual(g4["k_block"], 1792)
        self.assertEqual(d4["k_splits"], 2)
        self.assertEqual(d4["k_block"], 2368)
        self.assertEqual(4736 % d4["k_block"], 0)

    def test_incompatible_corun_builds_rejected_early(self):
        cfg_path = ROOT / "models/qwen2.5-7b.json"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad"
            with self.assertRaises(ValueError):
                build(cfg_path, None, out, placement="shared", fast_runtime=True,
                      skip_weights=True, tensor_parallel=4, ffn_tensor_parallel=8,
                      joint_prefill=True, joint_corun=True)
            with self.assertRaises(ValueError):
                build(cfg_path, None, out, placement="shared", fast_runtime=True,
                      skip_weights=True, tensor_parallel=4, ffn_tensor_parallel=4,
                      joint_corun=True)
            with self.assertRaises(ValueError):
                build(cfg_path, None, out, placement="shared", fast_runtime=True,
                      skip_weights=True, tensor_parallel=4, ffn_tensor_parallel=8,
                      tensor_auto_plan="auto", joint_corun=True)


class HostCorunPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        if CALIBRATION.is_file():
            from ace_compiler.corun_joint import _header
            cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
            # Use synthetic header structure with real calibration values if present
            cls.has_real_calib = True
        else:
            cls.has_real_calib = False
        (cls.dir / "corun_catalog.h").write_text(SYNTHETIC_CATALOG_H, encoding="ascii")
        subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-ffp-contract=off", "-I", str(ROOT / "include"), "-I", str(cls.dir),
                        str(ROOT / "tools/ace-run/corun_probe.c"),
                        "-o", str(cls.dir / "ace-corun-probe")], check=True)
        (cls.dir / "probe.cpp").write_text(PROBE_CPP, encoding="ascii")
        subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-ffp-contract=off", "-I", str(ROOT / "include"), "-I", str(cls.dir),
                        str(cls.dir / "probe.cpp"),
                        "-o", str(cls.dir / "ace-corun-probe-cpp")], check=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_c11_and_cpp20_match_across_policies_and_windows(self):
        windows = [
            dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=0),
            dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=50000),
            dict(rows=64, pos=128, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=50000),
            dict(rows=64, pos=448, p_layers=4, d_layers=4, batch=2, kv_sum=2562, budget_us=0),
            dict(rows=16, pos=0, p_layers=4, d_layers=0, batch=0, kv_sum=0, budget_us=0),
            dict(rows=0, pos=0, p_layers=0, d_layers=28, batch=2, kv_sum=2562, budget_us=50000),
            dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=1),
        ]
        for pname, pcode in POLICIES.items():
            c11 = probe(self.dir, pname, windows)
            lines = "\n".join(
                f"{pcode} {w['rows']} {w['pos']} {w['p_layers']} {w['d_layers']} "
                f"{w['batch']} {w['kv_sum']} {w['budget_us']}"
                for w in windows
            ) + "\n"
            cpp = subprocess.run([str(self.dir / "ace-corun-probe-cpp")],
                                 input=lines, text=True, capture_output=True, check=True)
            for rec, line in zip(c11, cpp.stdout.splitlines(), strict=True):
                s = rec["selected"]
                exp = (f"{s['kernel']} {s['mode']} {s['k_ovlp']} {s['handover']} "
                       f"{s['feasible']} {rec['fallback']} {s['roi_us']:.12g} {s['decode_us']:.12g}")
                self.assertEqual(line, exp)

    def test_2a_and_2b_synergy_under_50ms_budget(self):
        w = dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=50000)
        seq = probe(self.dir, "sequential", [w])[0]["selected"]
        j2a = probe(self.dir, "joint_2a", [w])[0]["selected"]
        j2b = probe(self.dir, "joint_2b", [w])[0]["selected"]
        jnt = probe(self.dir, "joint", [w])[0]["selected"]
        # Under 50 ms budget (clean 28L Decode ~ 47.95 ms), SOLO8 even at k_ovlp=1 exceeds 50 ms,
        # forcing both Sequential and 2A-only back to Serial, while 2B-only (k_ovlp=4 CORUN4)
        # also exceeds 50 ms (~50.9 ms), whereas Joint (2A+2B) selects CORUN4 + Host-Gate (k_ovlp=2)!
        self.assertEqual((KERNELS[seq["kernel"]], MODES[seq["mode"]]), ("SOLO8", "serial"))
        self.assertEqual((KERNELS[j2a["kernel"]], MODES[j2a["mode"]]), ("SOLO8", "serial"))
        self.assertEqual((KERNELS[j2b["kernel"]], MODES[j2b["mode"]]), ("SOLO8", "serial"))
        self.assertEqual(KERNELS[jnt["kernel"]], "CORUN4")
        self.assertEqual(MODES[jnt["mode"]], "host_gated")
        self.assertGreaterEqual(jnt["k_ovlp"], 1)
        self.assertLess(jnt["k_ovlp"], 4)
        self.assertLessEqual(jnt["decode_us"], 50000.0)
        self.assertLess(jnt["roi_us"], seq["roi_us"] - 5000.0)

    def test_budget_intervals_and_audit_journal(self):
        w0 = dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=0)
        q = probe(self.dir, "joint", [w0])[0]
        ranges = budget_ranges(self.dir, "joint", w0, q["options"])
        self.assertTrue(ranges[0]["fallback"])
        self.assertTrue(any(r["mode"] == "host_gated" and r["kernel"] == "CORUN4" for r in ranges))

        # Test CorunAudit with a host-gated + handover epoch (2 CORUN4 + 2 SOLO8 layers).
        w50 = dict(w0, budget_us=50000)
        q50 = probe(self.dir, "joint", [w50])[0]
        sel = q50["selected"]
        ko = sel["k_ovlp"]
        plan = dict(layers=28, dispatch_version=1, pim_phase_version=1,
                    prefill_channel_mask=15, pim_channel_mask=15,
                    layer_channels=[15] * 28,
                    placement=dict(policy="shared", masks=[0] * 28, replica_bytes=0))
        layout = dict(corun_policy="joint", decode_budget_us=50000,
                      corun_catalog_sha256="synthetic_catalog_sha256",
                      decode_thread=True, placement="shared", fast_runtime=True,
                      tensor_parallel=4)
        rec = dict(catalog="synthetic_catalog_sha256", profile=q50["profile"],
                   policy=q50["policy"], solo_kernel=q50["solo_kernel"],
                   count=len(q50["options"]), fallback=q50["fallback"],
                   dispatched=3, bound_layers=4, corun4_layers=ko, solo8_layers=4 - ko,
                   actual_mode=sel["mode"], actual_k_ovlp=ko,
                   selector_ticks=15000, decode_end_ticks=49500000,
                   host_gate_wait_ticks=12000000, window=w50, selected=sel)
        execution = dict(corun=[rec])
        plan_with_corun = dict(plan, corun_prefill=dict(sha256="synthetic_catalog_sha256"))
        audit = CorunAudit(self.dir, plan_with_corun, layout, 0, execution, 1)
        disp = DispatchAudit(plan_with_corun, layout)
        do_ser, got_ko = audit.epoch(disp, 13, 64, 24, 28, [1, 2], 2562)
        self.assertFalse(do_ser)
        self.assertEqual(got_ko, ko)
        disp.paired_epoch(0, 24, 28, pos=64, count=2, k_ovlp=got_ko)
        self.assertEqual(disp.count, 2)
        audit.finish()


if __name__ == "__main__":
    unittest.main()
