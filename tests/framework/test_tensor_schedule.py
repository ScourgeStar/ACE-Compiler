"""Static schedule checks and mutations of real optimized tensor IR."""
from copy import deepcopy
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.auto_plan import plan_tensor_projections, select_projection_plan
from ace_compiler.framework import OPT, apply_tensor_l2, build, read
from ace_compiler.pipeline import _access_profile_flag
from ace_compiler.stage_profile import parse_mlir_access_profiles
from ace_compiler.tensor_audit import predict_instructions, read_roi_counters
from ace_compiler.tensor_kernels import _tensor_funcs, compile_tensor_kernels
from ace_compiler.tensor_schedule import explain_tensor_plan, projection_layout, verify_tensor_lowering
from ace_compiler.weights import normalize_config

CONFIG = ROOT / "models/qwen2.5-7b.json"
CFG = normalize_config(read(CONFIG))
PLAN = dict(prefill_channel_mask=15, pim_channel_mask=15, pipeline_mode=1)


class TensorScheduleTests(unittest.TestCase):
    def test_grid_and_per_layer_work(self):
        b16, b32, b64 = buckets = explain_tensor_plan(CFG, 4, 8)["buckets"]
        self.assertEqual([(b["local_m_attn"], b["local_m_ffn"]) for b in buckets],
                         [(16, 16), (16, 32), (32, 64)])
        # Archived deltas use one layer for M16/M32 and four for M64.
        self.assertEqual([b["totals"]["avoided_pack_matrix_mov_vs_n256"] * layers
                          for b, layers in zip(buckets, (1, 1, 4))], [576576, 1661088, 13288704])
        self.assertTrue(all(p["n_block"] == 0 for b in buckets for p in b["projections"].values()))
        self.assertEqual(b16["projections"]["v"]["k_block"], 1792)
        self.assertEqual(b16["projections"]["gate"]["apack_span_bytes"], 96256)
        self.assertEqual(b32["projections"]["q"]["workers"], 8)
        self.assertEqual(b64["projections"]["gate"]["live_pack_payload_bytes"], 114688)
        self.assertEqual(b64["projections"]["gate"]["apack_span_bytes"], 143360)
        short, = explain_tensor_plan(CFG, 4, 8, valid_rows=17)["buckets"]
        self.assertEqual(short["totals"], b32["totals"])
        one_group, = explain_tensor_plan(CFG, 4, 4, prefill_threads=4, valid_rows=64)["buckets"]
        self.assertEqual((one_group["local_m_attn"], one_group["local_m_ffn"]), (64, 64))

    def test_span_and_payload_can_change_the_decision(self):
        p = select_projection_plan("gate", 64, 512, 9856, active_workers=8)
        self.assertEqual((p["k_block"], p["k_splits"], p["n_block"]), (896, 11, 0))
        self.assertLess(p["repack_payload_bytes"], p["partial_c_saved_bytes"])
        self.assertLess(p["partial_c_saved_bytes"], p["repack_span_bytes"])
        # A reachable strip case with the real K selector, outside 7B.
        for mode, nb in (("auto", 256), ("n0_odd", 0)):
            p = select_projection_plan("gate", 64, 512, 60032, mode=mode, active_workers=8)
            self.assertEqual((p["k_block"], p["k_splits"], p["n_block"]), (896, 67, nb))

    def test_instruction_mix_tracks_local_rows_and_layer_slices(self):
        # Archived one-layer Auto M16/M32, then four-layer M64 with
        # the same dispatched M32 attention and M64 FFN kernels.
        rows = explain_tensor_plan(CFG, 4, 8)["buckets"]
        expected = [[49021] * 4 + [28445] * 4, [92247] * 8, [1050524] * 8]
        for row, layers, counts in zip(rows, (1, 1, 4), expected):
            self.assertEqual([r["matrix_mov"] * layers for r in row["per_worker"]], counts)
            totals = row["totals"]
            self.assertEqual(totals["matrix_mov"], sum(totals[key + "_matrix_mov"]
                                                       for key in ("pack", "preload", "output", "release")))
        spec = plan_tensor_projections(CFG, 4, 8)
        kernels = {int(m): {name: projection_layout(p) for name, p in projs.items()}
                   for m, projs in spec["by_local_m"].items()}
        plan = dict(tensor=dict(degree=4, ffn_degree=8), layers=28)
        # A two-layer partial slice, then only a Decode, then one full-width layer.
        epochs = [dict(prefill=1, layer_begin=3, layer_end=5,
                       prefill_dispatch=dict(active_threads=4, ffn_active_threads=8, padded_rows=16)),
                  dict(prefill=0),
                  dict(prefill=2, layer_begin=0, layer_end=1,
                       prefill_dispatch=dict(active_threads=8, ffn_active_threads=8, padded_rows=32))]
        pred = predict_instructions(CFG, plan, kernels, epochs, 9)
        self.assertEqual(pred["per_core"]["matrix_mov"], [2*x+y for x, y in zip(*expected[:2])] + [0])
        macs_per_row = 3584 * (2 * 3584 + 2 * 512 + 3 * 18944)
        self.assertEqual(pred["totals"]["matrix_op"], 64 * macs_per_row // 512)

    def test_counters_use_first_roi_once(self):
        roi = "---------- Begin Simulation Statistics ----------\n"
        for i in range(2):
            for key in ("MatrixOP", "MatrixMov"):
                roi += f"board.processor.cores{i}.core.commitStats0.committedInstType::{key} {10+i} 0%\n"
        roi += "---------- End Simulation Statistics   ----------\n"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "stats.txt"
            path.write_text(roi + roi.replace("10 ", "19 "))
            self.assertEqual(read_roi_counters(path, 2), dict(matrix_op=[10, 11], matrix_mov=[10, 11]))
            for changed in (roi.replace("cores1", "cores0"), roi.replace("MatrixMov", "Matrix"),
                            roi.replace("End Simulation", "Incomplete Simulation")):
                path.write_text(changed)
                with self.assertRaises(ValueError):
                    read_roi_counters(path, 2)

    def test_reject_invalid_targets_before_creating_output(self):
        for bad in (True, -1, 0, 1000, 1025, 2**32, 524288.0):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                plan_tensor_projections(CFG, 4, 8, l2_bytes=bad)
        with self.assertRaises(ValueError):
            plan_tensor_projections(CFG, 3, 8)
        with self.assertRaises(ValueError):
            explain_tensor_plan(CFG, 4, 8, prefill_threads=4)
        with self.assertRaises(ValueError):
            explain_tensor_plan(CFG, 4, 8, valid_rows=65)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad"
            for kw in (dict(tensor_l2_bytes=1048576),
                       dict(tensor_auto_plan=True, tensor_l2_bytes=1048576, tensor_movement_timing=True),
                       dict(tensor_align_apack=True, tensor_movement_timing=True)):
                with self.subTest(options=kw), self.assertRaisesRegex(ValueError, "tensor|movement"):
                    build(CONFIG, None, out, placement="shared", tensor_parallel=4,
                          ffn_tensor_parallel=8, **kw)
                self.assertFalse(out.exists())

    def test_custom_gem5_target(self):
        plan = dict(tensor_auto_plan=plan_tensor_projections(CFG, 4, 8, l2_bytes=1048576))
        layout = {}
        with self.assertRaisesRegex(ValueError, "private-l2"):
            apply_tensor_l2(layout, plan, False)
        apply_tensor_l2(layout, plan, True)
        self.assertEqual(layout["tensor_l2_bytes"], 1048576)
        self.assertIn("l2-bytes=1048576", _access_profile_flag(1048576))


@unittest.skipUnless(OPT.is_file(), "requires ace-opt")
class LiveTensorScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = plan_tensor_projections(CFG, 4, 8)
        cls.ir = {m: cls.lower(m, cls.spec) for m in (16, 32, 64)}

    @staticmethod
    def lower(m, spec, align=False, *, fused=False):
        funcs = _tensor_funcs(CFG, m, PLAN, 4, 8, proj_overrides=spec["by_local_m"][str(m)],
                              fuse_siblings=fused)
        blocking = "--ace-prefill-tile-blocking" + ("=align-apack=true" if align else "")
        return subprocess.check_output(
            [OPT, "-", blocking, "--ace-kv-layout-fusion", "--ace-schedule-prefetch=prefetch-dist=16",
             _access_profile_flag(spec["l2_bytes"])], input="module {\n" + "\n".join(funcs) + "}\n",
            text=True)

    def test_sibling_kernel_layout_and_dispatch(self):
        ir = {m: self.lower(m, self.spec, fused=True) for m in self.ir}
        fusion = dict(sibling_shared_apack=True, bias_residual_tile=True, kv_epilogue=True)
        plan = dict(PLAN, compiler_plan=dict(prefill=dict(fusion=fusion)),
                    tensor=dict(degree=4, ffn_degree=8), layers=28)
        verify_tensor_lowering(CFG, plan, 4, 8, ir, auto_spec=self.spec)
        with self.assertRaisesRegex(ValueError, "sibling kernels"):
            verify_tensor_lowering(CFG, plan, 4, 8, self.ir, auto_spec=self.spec)
        for old, new in (("ace.weights_vnni2_2", "ace.weights_vnni2_0"),
                         ("ace.sibling_ns = array<i64: 896", "ace.sibling_ns = array<i64: 128"),
                         ("ace.sibling_ways = 2", "ace.sibling_ways = 3"),
                         ("ace.sibling_kv_flags = array<i32: 0, 0, 1>",
                          "ace.sibling_kv_flags = array<i32: 1, 0, 0>")):
            with self.subTest(field=old):
                self.assertIn(old, ir[64])
                with self.assertRaisesRegex(ValueError, "sibling"):
                    verify_tensor_lowering(CFG, plan, 4, 8, {**ir, 64: ir[64].replace(old, new, 1)},
                                           auto_spec=self.spec)
        kernels = {m: parse_mlir_access_profiles(t, require_movement=True, include_fused=True)
                   for m, t in ir.items()}
        # First ROI counters from the archived P91 one-layer driver runs.
        for m, expected in ((16, 250712), (32, 619680), (64, 1864480)):
            grid = dict(active_threads=4 if m == 16 else 8, ffn_active_threads=8, padded_rows=m)
            epoch = dict(prefill=1, layer_end=1, prefill_dispatch=grid)
            counts = predict_instructions(CFG, plan, kernels, [epoch], 9)
            self.assertEqual(counts["totals"]["matrix_mov"], expected)
            self.assertEqual(counts["per_core"]["matrix_mov"][-1], 0)
        fusion.update(sibling_shared_apack=False, bias_residual_tile=False, kv_epilogue=False)
        self.assertEqual(predict_instructions(CFG, plan, kernels, [epoch], 9)
                         ["totals"]["matrix_mov"], 2082616)

    def test_all_projections_and_custom_target(self):
        verify_tensor_lowering(CFG, PLAN, 4, 8, self.ir, auto_spec=self.spec)
        spec = plan_tensor_projections(CFG, 4, 8, l2_bytes=1048576)
        ir = {m: self.lower(m, spec, True) for m in self.ir}
        verify_tensor_lowering(CFG, PLAN, 4, 8, ir, auto_spec=spec, align_apack=True)
        self.assertEqual(spec["by_local_m"]["16"]["gate"]["k_block"], 3584)
        for key, new in (("alignment = 64", "alignment = 32"),
                         ("ace.l2_capacity_bytes = 1048576", "ace.l2_capacity_bytes = 524288")):
            with self.subTest(attr=key), self.assertRaises(ValueError):
                verify_tensor_lowering(CFG, PLAN, 4, 8, {**ir, 16: ir[16].replace(key, new, 1)},
                                       auto_spec=spec, align_apack=True)

    def test_undispatched_m64_attention_and_malformed_ir(self):
        changed = deepcopy(self.spec)
        changed["by_local_m"]["64"]["q"]["k_block"] = 3584
        alternate = self.lower(64, changed)
        # The alternate is self-consistent but violates the requested plan.
        with self.assertRaisesRegex(ValueError, "tensor_m64_q_proj.*k_block"):
            verify_tensor_lowering(CFG, PLAN, 4, 8, {**self.ir, 64: alternate}, auto_spec=self.spec)
        with self.assertRaisesRegex(ValueError, "all tensor MLIR"):
            verify_tensor_lowering(CFG, PLAN, 4, 8, {16: self.ir[16], 32: self.ir[32]}, auto_spec=self.spec)
        for pattern, replacement in (
            ("@tensor_m64_q_proj", "@tensor_m64_k_proj"),
            ("@tensor_m64_q_proj", "@tensor_m32_q_proj"),
            (r"func.func @tensor_m64_q_proj.*?\n  \}", ""),
            ("ace.anti_alias_pad = true", "ace.anti_alias_pad = false"),
            ("ace.apack_bytes = 143360", "ace.apack_bytes = 64"),
            ("ace.apack_repacks = 1", "ace.apack_repacks = 2"),
            ("ace.k_splits = 4", "ace.k_splits = 3"),
            (r"dram_read_bytes = \d+", "dram_read_bytes = 1"),
            (r"dram_write_bytes = \d+", "dram_write_bytes = 1"),
            ("ace.n_blocks = 1", "ace.n_block = 256 : i64, ace.n_blocks = 1"),
            ("memref<448x5x32xbf16>", "memref<448x4x32xbf16>"),
            ("606208, 64, 32, 1", "75776, 64, 32, 1"),
            ("arith.constant 3584 : index", "arith.constant 1792 : index"),
            ("ace.tilemovcol_insert", "invalid.transpose"),
        ):
            with self.subTest(pattern=pattern):
                faulty, count = re.subn(pattern, replacement, self.ir[64], count=1, flags=re.S)
                self.assertEqual(count, 1)
                with self.assertRaises(ValueError):
                    verify_tensor_lowering(CFG, PLAN, 4, 8, {**self.ir, 64: faulty}, auto_spec=self.spec)

    def test_manual_grouped_aligned_schedule(self):
        ir, groups = {}, {}
        for m in self.ir:
            funcs = _tensor_funcs(CFG, m, PLAN, 4, 8, group_panels=True, prefer_single_k=True)
            ir[m] = subprocess.check_output(
                [OPT, "-", "--ace-prefill-tile-blocking=n-block=256 align-apack=true",
                 "--ace-kv-layout-fusion", "--ace-schedule-prefetch=prefetch-dist=16",
                 _access_profile_flag(524288)], input="module {\n" + "\n".join(funcs) + "}\n", text=True)
            groups[str(m)] = {n: k["panel32_group"] for n, k in parse_mlir_access_profiles(ir[m]).items()}
        plan = dict(PLAN, tensor_panel32_groups=groups, tensor_n_block=256, tensor_prefer_single_k=True)
        verify_tensor_lowering(CFG, plan, 4, 8, ir, align_apack=True)
        wrong_groups = deepcopy(groups)
        wrong_groups["16"]["q"] = 1
        for options in (dict(tensor_panel32_groups=wrong_groups), dict(tensor_prefer_single_k=False),
                        dict(tensor_n_block=0), dict(tensor_n_block=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                verify_tensor_lowering(CFG, dict(plan, **options), 4, 8, ir, align_apack=True)

    def test_failed_lowering_does_not_publish_or_mutate(self):
        def corrupt(folder, stem, *args, **kwargs):
            m = int(stem.removeprefix("tensor_m"))
            text = self.ir[m].replace("ace.apack_repacks = 1", "ace.apack_repacks = 9", 1)
            (folder / f"{stem}.opt.mlir").write_text(text, encoding="utf-8")
            return folder / f"{stem}.o"

        with tempfile.TemporaryDirectory() as td, patch(
                "ace_compiler.tensor_kernels._compile_prefill_variant", side_effect=corrupt):
            plan = dict(PLAN)
            with self.assertRaisesRegex(ValueError, "inconsistent MLIR"):
                compile_tensor_kernels(CFG, Path(td), OPT, plan, 4, 8, auto_plan=True)
            self.assertEqual(list(Path(td).iterdir()), [])
            self.assertEqual(plan, PLAN)


if __name__ == "__main__":
    unittest.main()
