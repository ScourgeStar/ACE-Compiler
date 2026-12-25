"""P8.2/P8.3 Fixed-Work Multi-Epoch Episode Replay & Blind Compiler-Descriptor Evaluator.

Upgrades in P8.3:
  1. Single-Truth MLIR Integration: Automatically compiles & parses `opt.mlir` via
     `ace-opt` for all three local M kernels (`M in {16, 32, 64}`) whenever `ace-opt`
     is built in `build/ace-framework/tools/ace-opt/ace-opt` (`mlir_verified == True`,
     `verified_local_ms == [16, 32, 64]`).
  2. Exact 1-to-1 C/Python Selector Parity: `_select_profile_action` and
     `select_k_with_fixed_v2_gate` match `ace_profile_select_joint_action` and
     `ace_profile_select_k_fixed_gate` in `include/ace/Runtime/ace_stage_profile.h`
     (`8/8` identical actions and `< 0.05 us` prediction agreement on `profile_probe.py`).
  3. Full Provenance & Permutation Transparency: Records `tpot_slo_us`, `ttft_slo_us`,
     2P2D calibration struct, `profile_sha256`, `mlir_verified`, explicit
     `fragment_commit_us` (plus `ttft_p8_commit_us` backwards-compatible alias), and
     evaluates all non-identity permutations `shift in {1, 2, 3}`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "experiments/placement") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments/placement"))

from ace_compiler.stage_profile import build_compiled_stage_profile, permute_stage_profile
import p8_stage_model as sm

B3_POLICIES = (
    "serial",
    "k2_basic",
    "k2_aware",
    "k4_basic",
    "k4_aware",
    "k8_basic",
    "k8_aware",
    "queue_only",
    "profile",
    "profile_permuted",
)

_MLIR_VARIANT_CACHE: dict[str, dict[int, str]] = {}


def load_or_compile_mlir_variants(
    cfg: dict,
    *,
    tp: int = 4,
    ffn_tp: int = 8,
    prefill_ch_mask: int = 15,
    pim_ch_mask: int = 15,
    n_block: Optional[int] = None,
    fuse_kv_epilogue: bool = True,
    ace_opt_path: Optional[Path] = None,
) -> Optional[dict[int, str]]:
    """Run `ace-opt` on `tensor_m{16,32,64}` to obtain true `opt.mlir` if `ace-opt` is available."""
    opt_bin = ace_opt_path or (ROOT / "build/ace-framework/tools/ace-opt/ace-opt")
    if not opt_bin.is_file():
        return None
    key_obj = {
        "cfg": {k: cfg[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                     "num_key_value_heads", "head_dim", "qkv_bias")},
        "tp": tp,
        "ffn_tp": ffn_tp,
        "pre_m": prefill_ch_mask,
        "pim_m": pim_ch_mask,
        "n_block": n_block,
        "fuse_kv": fuse_kv_epilogue,
        "opt_mtime": opt_bin.stat().st_mtime_ns,
    }
    cache_key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()
    if cache_key in _MLIR_VARIANT_CACHE:
        return _MLIR_VARIANT_CACHE[cache_key]

    from ace_compiler.tensor_kernels import _tensor_funcs
    plan = {
        "prefill_channel_mask": prefill_ch_mask,
        "pim_channel_mask": pim_ch_mask,
        "pipeline_mode": 1,
    }
    tb_pass = (
        "--ace-prefill-tile-blocking"
        if n_block is None
        else f"--ace-prefill-tile-blocking=n-block={int(n_block)}"
    )
    kv_pass = (
        "--ace-kv-layout-fusion"
        if fuse_kv_epilogue
        else "--ace-kv-layout-fusion=fuse-kv-epilogue=false"
    )
    variants: dict[int, str] = {}
    with tempfile.TemporaryDirectory(prefix="ace-p83-mlir-") as td:
        tdir = Path(td)
        for loc_m in (16, 32, 64):
            src = tdir / f"tensor_m{loc_m}.mlir"
            dst = tdir / f"tensor_m{loc_m}.opt.mlir"
            src.write_text("module {\n" + "\n".join(_tensor_funcs(cfg, loc_m, plan, tp, ffn_tp)) + "\n}\n",
                           encoding="utf-8")
            subprocess.run(
                [
                    str(opt_bin),
                    str(src),
                    tb_pass,
                    kv_pass,
                    "--ace-schedule-prefetch=prefetch-dist=16",
                    "--ace-emit-access-profile=ddr-channels=4 emit-schedule-plan=true",
                    "-o",
                    str(dst),
                ],
                check=True,
            )
            variants[loc_m] = dst.read_text(encoding="utf-8")
    _MLIR_VARIANT_CACHE[cache_key] = variants
    return variants


@dataclass(frozen=True)
class CompilerDescriptorCalib:
    """2P2D-only hardware calibration mapping compiler stage bytes/FLOPs -> standalone us."""
    qkv_bw_bytes_per_us: float = 41318.787119987
    o_bw_bytes_per_us: float = 41318.787119987
    ffn_bw_bytes_per_us: float = 36608.1311778497
    attn_us_per_elem: float = 0.00203264792521909
    attn_l2_spill_gain: float = 0.05
    norm_fixed_us: float = 109.35225
    reduce_o_bw_bytes_per_us: float = 15000.6835334997
    reduce_down_bw_bytes_per_us: float = 30058.2696650857
    pim_bw_bytes_per_us: float = 371937.016684006
    pim_cmd_us: float = 1.05
    decode_cpu_us_per_hq_tok: float = 0.00362598768752595
    decode_cpu_fixed_us: float = 119.951244247638


def _bucket_for_rows(stage_profile: dict, valid_rows: int) -> dict:
    idx = 0 if valid_rows <= 16 else (1 if valid_rows <= 32 else 2)
    return stage_profile["buckets"][idx]


def build_default_7b_stage_profile(cfg: dict) -> dict:
    mlir_vars = load_or_compile_mlir_variants(cfg, tp=4, ffn_tp=8)
    return build_compiled_stage_profile(
        cfg, tp=4, ffn_tp=8, prefill_threads=8, mlir_variants=mlir_vars
    )


def calibrate_compiler_descriptors_2p2d(
    report_path: Path,
    stage_profile: Optional[dict] = None,
    cal_cases: Iterable[str] = ("moderate_2p2d", "long_2p2d"),
) -> CompilerDescriptorCalib:
    """Fit stage-byte -> standalone timing rates STRICTLY on shallow 2P2D controls."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    if stage_profile is None:
        stage_profile = build_default_7b_stage_profile(cfg)
    specs = {s["case"]: s for s in data["specs"]}
    by_case: dict[str, dict] = {}
    for r in data["rows"]:
        by_case.setdefault(r["case"], {})[r["arm"]] = r

    qkv_bws, ffn_bws, attn_rates = [], [], []
    norm_vals, redo_bws, redd_bws = [], [], []
    dec_samples = []

    hq = float(cfg["num_attention_heads"])
    hkv = float(cfg["num_key_value_heads"])
    d = float(cfg["hidden_size"])

    for cname in cal_cases:
        sp = specs[cname]
        pre = by_case[cname]["prefill"]
        dec = by_case[cname]["decode"]
        pl = int(sp["p_layers"])
        dl = int(sp["d_layers"])
        valid = int(sp["valid"])
        pos = int(sp["pos"])
        b = _bucket_for_rows(stage_profile, valid)
        st = b["stages"]

        qkv_1l = pre["qkv_us"] / pl
        ffn_1l = pre["ffn_us"] / pl
        atno_1l = pre["attn_o_us"] / pl
        norm_vals.append(pre["norm_us"] / pl)

        qkv_bytes = st["qkv"]["dram_read_bytes"] + st["qkv"]["dram_write_bytes"]
        o_bytes = st["o_proj"]["dram_read_bytes"] + st["o_proj"]["dram_write_bytes"]
        ffn_bytes = st["ffn"]["dram_read_bytes"] + st["ffn"]["dram_write_bytes"]
        qkv_bw = qkv_bytes / max(1.0, qkv_1l)
        qkv_bws.append(qkv_bw)
        ffn_bws.append(ffn_bytes / max(1.0, ffn_1l))

        o_est = o_bytes / max(1.0, qkv_bw)
        attn_1l = max(10.0, atno_1l - o_est)
        avg_kv = pos + 0.5 * valid
        elems = max(1.0, valid * hq * avg_kv)
        attn_rates.append(attn_1l / elems)

        padded_m = int(b["padded_m"])
        redo_bytes = (b["tp_attn"] + 1) * padded_m * d * 4 + padded_m * d * 6
        redd_bytes = (b["tp_ffn"] + 1) * padded_m * d * 4 + padded_m * d * 4
        redo_bws.append(redo_bytes / max(1.0, pre["reduce_o_us"] / pl))
        redd_bws.append(redd_bytes / max(1.0, pre["reduce_down_us"] / pl))

        kv_sum = sum(int(x) + 1 for x in sp["input_kv"])
        dec_samples.append((kv_sum, int(sp["batch"]), dec["decode_us"] / dl, dec["active_us"] / dl))

    qkv_bw_mean = sum(qkv_bws) / len(qkv_bws)
    ffn_bw_mean = sum(ffn_bws) / len(ffn_bws)

    dec_desc = stage_profile["decode"]
    w_bytes = float(dec_desc["weight_bytes_per_layer"])
    kv_b_tok = float(dec_desc["kv_bytes_per_token_per_layer"])
    if len(dec_samples) >= 2 and dec_samples[1][0] != dec_samples[0][0]:
        (kv0, b0, d0, a0), (kv1, b1, d1, a1) = dec_samples[0], dec_samples[1]
        cpu0, cpu1 = max(1.0, d0 - a0), max(1.0, d1 - a1)
        cpu_slope = max(0.0005, (cpu1 - cpu0) / (hq * (kv1 - kv0)))
        cpu_fix = max(1.0, cpu0 - cpu_slope * hq * kv0)

        cmds0 = 7.0 + 2.0 * hkv * b0
        pim_b0 = w_bytes + kv_b_tok * kv0
        cmd_us = 1.05
        pim_bw = pim_b0 / max(10.0, a0 - cmds0 * cmd_us)
    else:
        cpu_slope, cpu_fix, cmd_us, pim_bw = 0.0042, 22.0, 1.05, 395000.0

    return CompilerDescriptorCalib(
        qkv_bw_bytes_per_us=qkv_bw_mean,
        o_bw_bytes_per_us=qkv_bw_mean,
        ffn_bw_bytes_per_us=ffn_bw_mean,
        attn_us_per_elem=sum(attn_rates) / len(attn_rates),
        attn_l2_spill_gain=0.05,
        norm_fixed_us=sum(norm_vals) / len(norm_vals),
        reduce_o_bw_bytes_per_us=sum(redo_bws) / len(redo_bws),
        reduce_down_bw_bytes_per_us=sum(redd_bws) / len(redd_bws),
        pim_bw_bytes_per_us=pim_bw,
        pim_cmd_us=cmd_us,
        decode_cpu_us_per_hq_tok=cpu_slope,
        decode_cpu_fixed_us=cpu_fix,
    )


def profile_from_compiler_descriptors(
    stage_profile: dict,
    spec: dict,
    calib: Optional[CompilerDescriptorCalib] = None,
    private_l2_bytes: int = 512 * 1024,
) -> sm.LayerStageProfile:
    """Synthesize `LayerStageProfile` purely from compiler `stage_profile` + 2P2D calibration."""
    if calib is None:
        calib = CompilerDescriptorCalib()
    valid = int(spec["valid"])
    pos = int(spec["pos"])
    pl = int(spec["p_layers"])
    dl = int(spec["d_layers"])
    batch = int(spec["batch"])
    kv_sum = int(spec["kv_sum"]) if "kv_sum" in spec else sum(int(n) + 1 for n in spec["input_kv"])

    eff_rows = valid if valid > 0 else 64
    b = _bucket_for_rows(stage_profile, eff_rows)
    st = b["stages"]
    d = int(stage_profile["hidden_size"])
    inter = int(stage_profile["intermediate_size"])
    hq = int(stage_profile["num_q_heads"])
    hkv = int(stage_profile["num_kv_heads"])
    dh = int(stage_profile["head_dim"])
    padded_m = int(b["padded_m"])

    qkv_bytes = st["qkv"]["dram_read_bytes"] + st["qkv"]["dram_write_bytes"]
    o_bytes = st["o_proj"]["dram_read_bytes"] + st["o_proj"]["dram_write_bytes"]
    ffn_bytes = st["ffn"]["dram_read_bytes"] + st["ffn"]["dram_write_bytes"]
    attn_extra_bytes = st["attn_kv"]["dram_read_bytes"] + st["attn_kv"]["dram_write_bytes"]

    qkv_1l = qkv_bytes / calib.qkv_bw_bytes_per_us
    o_1l = o_bytes / calib.o_bw_bytes_per_us
    ffn_1l = ffn_bytes / calib.ffn_bw_bytes_per_us

    kv_heads_loc = max(1, hkv // max(1, int(b["tp_attn"])))
    kv_ws = int(kv_heads_loc * (pos + eff_rows) * dh * 4)
    spill = max(0.0, (kv_ws - private_l2_bytes) / float(private_l2_bytes))
    avg_kv = pos + 0.5 * eff_rows
    attn_1l = (eff_rows * hq * avg_kv) * calib.attn_us_per_elem * (1.0 + calib.attn_l2_spill_gain * min(1.5, spill))
    attn_1l += attn_extra_bytes / calib.ffn_bw_bytes_per_us

    redo_bytes = (int(b["tp_attn"]) + 1) * padded_m * d * 4 + padded_m * d * 6
    redd_bytes = (int(b["tp_ffn"]) + 1) * padded_m * d * 4 + padded_m * d * 4
    reduce_o_1l = redo_bytes / calib.reduce_o_bw_bytes_per_us
    reduce_down_1l = redd_bytes / calib.reduce_down_bw_bytes_per_us

    dec_desc = stage_profile["decode"]
    raw_mb = int(dec_desc.get("decode_micro_batch", 0) or 0)
    mb = raw_mb if raw_mb > 0 else max(1, batch)
    groups = (batch + mb - 1) // mb if batch > 0 else 0
    if dl > 0 and batch > 0:
        pim_bytes = groups * dec_desc["weight_bytes_per_layer"] + dec_desc["kv_bytes_per_token_per_layer"] * kv_sum
        cmds = groups * dec_desc["linear_cmds_per_microbatch"] + batch * dec_desc["kv_cmds_per_req"]
        pim_act_1l = pim_bytes / calib.pim_bw_bytes_per_us + cmds * calib.pim_cmd_us
        cpu_1l = calib.decode_cpu_fixed_us + hq * kv_sum * calib.decode_cpu_us_per_hq_tok
        d_1l = pim_act_1l + cpu_1l
        rho = min(0.95, max(0.05, pim_act_1l / d_1l))
    else:
        d_1l = 0.0
        rho = 0.0

    gate_ok = bool(spec.get("gate", pos >= 128)) and (pos >= 128) and pl > 0 and dl > 0
    return sm.LayerStageProfile(
        norm_us=calib.norm_fixed_us if pl > 0 else 0.0,
        qkv_us=qkv_1l if pl > 0 else 0.0,
        attn_o_us=(attn_1l + o_1l) if pl > 0 else 0.0,
        reduce_o_us=reduce_o_1l if pl > 0 else 0.0,
        ffn_us=ffn_1l if pl > 0 else 0.0,
        reduce_down_us=reduce_down_1l if pl > 0 else 0.0,
        decode_layer_us=d_1l,
        pim_active_frac=rho,
        kv_workset_bytes=kv_ws,
        p_layers=pl,
        d_layers=dl,
        valid_rows=eff_rows,
        pos_offset=pos,
        batch_size=batch,
        kv_sum=kv_sum,
        gate_eligible=gate_ok,
        hidden_size=d,
        intermediate_size=inter,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=dh,
        p_groups=int(b["attn_groups"]),
        ffn_groups=int(b["ffn_groups"]),
        explicit_attn_us=attn_1l if pl > 0 else 0.0,
        explicit_o_proj_us=o_1l if pl > 0 else 0.0,
    )


def evaluate_dual_mode_archive(
    report_path: Path,
    aware_policy: str = "dynamic_v2",
    hw: Optional[sm.ModelHardwareParams] = None,
) -> dict:
    """Compare Mode 1 (`oracle_standalone`) vs Mode 2 (`blind_compiler`) on Stage A archive."""
    if hw is None:
        hw = sm.ModelHardwareParams()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    stage_prof = build_default_7b_stage_profile(cfg)
    calib = calibrate_compiler_descriptors_2p2d(report_path, stage_prof)

    oracle_eval = sm.evaluate_archive(report_path, aware_policy, hw)

    specs = {s["case"]: s for s in data["specs"]}
    by_case: dict[str, dict] = {}
    for r in data["rows"]:
        by_case.setdefault(r["case"], {})[r["arm"]] = r

    blind_cases = {}
    eb_list, ea_list, ed_list, ed_4p28d = [], [], [], []
    holdout_eb, holdout_ea, holdout_ed = [], [], []
    for cname, arms in by_case.items():
        if not {"basic", "aware"} <= arms.keys():
            continue
        sp = specs[cname]
        prof = profile_from_compiler_descriptors(stage_prof, sp, calib, hw.private_l2_bytes)
        pb = sm.simulate_epoch(prof, "basic", hw)
        pa = sm.simulate_epoch(prof, aware_policy, hw)
        mb, ma = arms["basic"]["roi_us"], arms["aware"]["roi_us"]
        eb = pb["roi_us"] - mb
        ea = pa["roi_us"] - ma
        ed = (pb["roi_us"] - pa["roi_us"]) - (mb - ma)
        eb_list.append(abs(eb))
        ea_list.append(abs(ea))
        ed_list.append(abs(ed))
        is_cal = cname in ("moderate_2p2d", "long_2p2d")
        if not is_cal:
            holdout_eb.append(abs(eb))
            holdout_ea.append(abs(ea))
            holdout_ed.append(abs(ed))
        if sp["p_layers"] == 4 and sp["d_layers"] == 28:
            ed_4p28d.append(abs(ed))
        blind_cases[cname] = {
            "is_2p2d_calibration_case": is_cal,
            "meas_basic_ms": round(mb / 1e3, 3),
            "pred_basic_ms": round(pb["roi_us"] / 1e3, 3),
            "err_basic_ms": round(eb / 1e3, 3),
            "meas_aware_ms": round(ma / 1e3, 3),
            "pred_aware_ms": round(pa["roi_us"] / 1e3, 3),
            "err_aware_ms": round(ea / 1e3, 3),
            "meas_delta_ms": round((mb - ma) / 1e3, 3),
            "pred_delta_ms": round((pb["roi_us"] - pa["roi_us"]) / 1e3, 3),
            "err_delta_ms": round(ed / 1e3, 3),
        }

    n_all = len(ed_list) or 1
    n_ho = len(holdout_ed) or 1
    return {
        "report": str(report_path),
        "aware_policy": aware_policy,
        "mlir_verified": stage_prof["mlir_verified"],
        "verified_local_ms": stage_prof["verified_local_ms"],
        "profile_sha256": stage_prof["profile_sha256"],
        "calibration_2p2d": asdict(calib),
        "oracle_standalone": oracle_eval["summary"],
        "blind_compiler": {
            "all_6_cases": {
                "basic_mae_ms": round(sum(eb_list) / n_all / 1e3, 3),
                "aware_mae_ms": round(sum(ea_list) / n_all / 1e3, 3),
                "delta_mae_ms": round(sum(ed_list) / n_all / 1e3, 3),
                "delta_mae_4p28d_ms": round(sum(ed_4p28d) / len(ed_4p28d) / 1e3, 3) if ed_4p28d else None,
            },
            "unseen_2p14d_and_4p28d": {
                "cases": len(holdout_ed),
                "basic_mae_ms": round(sum(holdout_eb) / n_ho / 1e3, 3),
                "aware_mae_ms": round(sum(holdout_ea) / n_ho / 1e3, 3),
                "delta_mae_ms": round(sum(holdout_ed) / n_ho / 1e3, 3),
            },
            "cases": blind_cases,
        },
    }


def _select_profile_action(
    decision_stage_profile: dict,
    base_spec: dict,
    rem_p: int,
    d_layers: int,
    step_idx: int,
    now_us: float,
    tpot_slo_us: float,
    ttft_slo_us: float,
    calib: CompilerDescriptorCalib,
    hw: sm.ModelHardwareParams,
    *,
    max_itl_age_us: float = 0.0,
    fixed_v2_gate_only: bool = False,
) -> tuple[int, str, dict]:
    """1-to-1 match with `ace_profile_select_joint_action_ex` in `ace_stage_profile.h`."""
    if rem_p <= 0:
        return 0, "basic", {}
    k_cands = sorted({min(k, rem_p) for k in (2, 4, 8) if k > 0})
    pos_off = int(base_spec["pos"])
    if fixed_v2_gate_only:
        pol_cands: tuple[str, ...] = ("dynamic_v2",) if (d_layers > 0 and pos_off >= 128) else ("basic",)
    else:
        pol_cands = ("basic", "dynamic_v2") if d_layers > 0 else ("basic",)

    scores: dict[str, dict] = {}
    joint_feasible = []
    tpot_feasible = []

    for k in k_cands:
        sp = dict(base_spec)
        sp["p_layers"] = k
        sp["d_layers"] = d_layers
        sp["input_kv"] = [int(x) + step_idx for x in base_spec["input_kv"]]
        sp["gate"] = bool(k > 0 and d_layers > 0 and pos_off >= 128)
        prof = profile_from_compiler_descriptors(decision_stage_profile, sp, calib, hw.private_l2_bytes)
        sim_basic = sm.simulate_epoch(prof, "basic", hw)
        basic_roi = sim_basic["roi_us"]
        slices_left = (rem_p + k - 1) // k

        for pol in pol_cands:
            sim = sim_basic if pol == "basic" else sm.simulate_epoch(prof, pol, hw)
            roi = sim["roi_us"]
            dec_us = sim["decode_us"] if d_layers > 0 else 0.0
            pred_ttft_us = now_us + slices_left * roi
            tpot_ok = (d_layers == 0) or (tpot_slo_us <= 0.0) or ((max_itl_age_us + roi) <= tpot_slo_us)
            ttft_ok = (ttft_slo_us <= 0.0) or (pred_ttft_us <= ttft_slo_us)
            key = f"k{k}_{pol}"
            gain_vs_basic = (basic_roi - roi) / max(1.0, basic_roi)
            eff_roi = roi * (
                1.002 if ((not fixed_v2_gate_only) and pol != "basic" and gain_vs_basic < 0.0035) else 1.0
            )
            over_tpot = (
                max(0.0, (max_itl_age_us + roi) - tpot_slo_us) * 5.0
                if (d_layers > 0 and tpot_slo_us > 0.0)
                else 0.0
            )
            over_ttft = max(0.0, pred_ttft_us - ttft_slo_us) * 2.0 if ttft_slo_us > 0.0 else 0.0
            obj = eff_roi / k + 0.22 * dec_us + over_tpot + over_ttft
            scores[key] = {
                "k": k,
                "gate_policy": pol,
                "pred_roi_us": round(roi, 3),
                "pred_decode_us": round(dec_us, 3),
                "pred_fragment_commit_us": round(pred_ttft_us, 3),
                "pred_gate_wait_us": round(sim["gate_wait_us"], 3),
                "tpot_ok": tpot_ok,
                "ttft_ok": ttft_ok,
                "score": round(obj, 3),
            }
            if tpot_ok and ttft_ok:
                joint_feasible.append(key)
            elif tpot_ok:
                tpot_feasible.append(key)

    pool = joint_feasible if joint_feasible else (tpot_feasible if tpot_feasible else list(scores.keys()))
    best_key = min(pool, key=lambda name: scores[name]["score"])
    chosen = scores[best_key]
    return int(chosen["k"]), str(chosen["gate_policy"]), scores


def select_k_with_fixed_v2_gate(
    decision_stage_profile: dict,
    base_spec: dict,
    *,
    rem_p: int = 8,
    d_layers: int = 28,
    tpot_slo_us: float = 106000.0,
    ttft_slo_us: float = 320000.0,
    calib: Optional[CompilerDescriptorCalib] = None,
    hw: Optional[sm.ModelHardwareParams] = None,
) -> tuple[int, str, dict]:
    """P8.3 slice-depth `K` selector with Controller v2 fixed on eligible (`pos >= 128`) windows."""
    return _select_profile_action(
        decision_stage_profile,
        base_spec,
        rem_p,
        d_layers,
        0,
        0.0,
        tpot_slo_us,
        ttft_slo_us,
        calib or CompilerDescriptorCalib(),
        hw or sm.ModelHardwareParams(),
        fixed_v2_gate_only=True,
    )


def replay_b3_fixed_work_episode(
    cfg: dict,
    base_spec: dict,
    policy: str,
    *,
    p_layers_total: int = 8,
    decode_steps_total: int = 4,
    d_layers_per_step: int = 28,
    tpot_slo_us: float = 106000.0,
    ttft_slo_us: float = 320000.0,
    permuted_shift: int = 2,
    fixed_v2_gate_only: bool = False,
    calib: Optional[CompilerDescriptorCalib] = None,
    hw: Optional[sm.ModelHardwareParams] = None,
    true_stage_profile: Optional[dict] = None,
    oracle_1l_profile: Optional[sm.LayerStageProfile] = None,
) -> dict:
    """Drain an exact fixed-work episode (`8P + 4 x 28D`) under a B3 policy."""
    if policy not in B3_POLICIES:
        raise ValueError(f"unsupported B3 policy {policy}; expected one of {B3_POLICIES}")
    if hw is None:
        hw = sm.ModelHardwareParams()
    if calib is None:
        calib = CompilerDescriptorCalib()
    if true_stage_profile is None:
        true_stage_profile = build_default_7b_stage_profile(cfg)

    decision_prof = (
        permute_stage_profile(true_stage_profile, shift=permuted_shift)
        if policy == "profile_permuted"
        else true_stage_profile
    )

    rem_p = int(p_layers_total)
    rem_d_steps = int(decode_steps_total)
    step_idx = 0
    now_us = 0.0
    frag_done_us: Optional[float] = None
    last_token_commit_us = 0.0

    cad_pre_1l_us = 0.0
    cad_dec_us = 0.0

    epochs = []
    itls_us = []
    total_gate_wait_us = 0.0
    epoch_idx = 0
    pos_off = int(base_spec["pos"])

    while rem_p > 0 or rem_d_steps > 0:
        cand_scores: dict = {}
        if policy == "serial":
            if rem_p > 0:
                k_cur, d_cur, gate_pol = rem_p, 0, "serial"
            else:
                k_cur, d_cur, gate_pol = 0, d_layers_per_step, "serial"
        elif policy.startswith("k") and "_" in policy:
            k_tag, g_tag = policy.split("_", 1)
            k_fixed = int(k_tag[1:])
            k_cur = min(k_fixed, rem_p) if rem_p > 0 else 0
            d_cur = d_layers_per_step if rem_d_steps > 0 else 0
            gate_pol = (
                ("dynamic_v2" if g_tag == "aware" else "basic")
                if (k_cur > 0 and d_cur > 0 and pos_off >= 128)
                else "basic"
            )
        elif policy == "queue_only":
            d_cur = d_layers_per_step if rem_d_steps > 0 else 0
            if rem_p <= 0:
                k_cur, gate_pol = 0, "basic"
            elif d_cur == 0:
                k_cur, gate_pol = rem_p, "basic"
            else:
                dec_est = cad_dec_us if cad_dec_us > 0.0 else (tpot_slo_us * 0.25)
                budget = tpot_slo_us - dec_est
                if ttft_slo_us > 0.0 and now_us < 0.70 * ttft_slo_us:
                    budget -= 0.10 * tpot_slo_us
                if cad_pre_1l_us <= 0.0:
                    k_raw = 8
                elif budget <= 0.0:
                    k_raw = 2
                else:
                    fit = int(budget // cad_pre_1l_us)
                    k_raw = 2 if fit <= 2 else (4 if fit < 8 else 8)
                k_cur = min(rem_p, k_raw)
                gate_pol = "dynamic_v2" if (fixed_v2_gate_only and pos_off >= 128) else "basic"
                cand_scores = {
                    "queue_cadence": {
                        "cad_pre_1l_us": round(cad_pre_1l_us, 3),
                        "cad_dec_us": round(cad_dec_us, 3),
                        "budget_us": round(budget, 3),
                        "chosen_k": k_cur,
                    }
                }
        else:
            d_cur = d_layers_per_step if rem_d_steps > 0 else 0
            k_cur, gate_pol, cand_scores = _select_profile_action(
                decision_prof,
                base_spec,
                rem_p,
                d_cur,
                step_idx,
                now_us,
                tpot_slo_us,
                ttft_slo_us,
                calib,
                hw,
                fixed_v2_gate_only=fixed_v2_gate_only,
            )

        ep_spec = dict(base_spec)
        ep_spec["p_layers"] = k_cur
        ep_spec["d_layers"] = d_cur
        ep_spec["input_kv"] = [int(x) + step_idx for x in base_spec["input_kv"]]
        ep_spec["gate"] = bool(k_cur > 0 and d_cur > 0 and pos_off >= 128)

        if oracle_1l_profile is not None:
            kv_base = max(1, oracle_1l_profile.kv_sum)
            kv_now = sum(int(x) + 1 for x in ep_spec["input_kv"])
            d_scale = 1.0 + 0.05 * ((kv_now - kv_base) / float(kv_base))
            true_ep_prof = sm.LayerStageProfile(
                norm_us=oracle_1l_profile.norm_us if k_cur > 0 else 0.0,
                qkv_us=oracle_1l_profile.qkv_us if k_cur > 0 else 0.0,
                attn_o_us=oracle_1l_profile.attn_o_us if k_cur > 0 else 0.0,
                reduce_o_us=oracle_1l_profile.reduce_o_us if k_cur > 0 else 0.0,
                ffn_us=oracle_1l_profile.ffn_us if k_cur > 0 else 0.0,
                reduce_down_us=oracle_1l_profile.reduce_down_us if k_cur > 0 else 0.0,
                decode_layer_us=(oracle_1l_profile.decode_layer_us * d_scale) if d_cur > 0 else 0.0,
                pim_active_frac=oracle_1l_profile.pim_active_frac if d_cur > 0 else 0.0,
                kv_workset_bytes=oracle_1l_profile.kv_workset_bytes,
                p_layers=k_cur,
                d_layers=d_cur,
                valid_rows=oracle_1l_profile.valid_rows,
                pos_offset=oracle_1l_profile.pos_offset,
                batch_size=oracle_1l_profile.batch_size if d_cur > 0 else 0,
                kv_sum=kv_now if d_cur > 0 else 0,
                gate_eligible=bool(k_cur > 0 and d_cur > 0 and pos_off >= 128),
                hidden_size=oracle_1l_profile.hidden_size,
                intermediate_size=oracle_1l_profile.intermediate_size,
                num_q_heads=oracle_1l_profile.num_q_heads,
                num_kv_heads=oracle_1l_profile.num_kv_heads,
                head_dim=oracle_1l_profile.head_dim,
                p_groups=oracle_1l_profile.p_groups,
                ffn_groups=oracle_1l_profile.ffn_groups,
            )
        else:
            true_ep_prof = profile_from_compiler_descriptors(
                true_stage_profile, ep_spec, calib, hw.private_l2_bytes
            )

        if k_cur == 0 and d_cur > 0:
            dur_us = d_cur * true_ep_prof.decode_layer_us
            sim_res = {
                "roi_us": dur_us,
                "prefill_us": 0.0,
                "decode_us": dur_us,
                "gate_wait_us": 0.0,
            }
        elif d_cur == 0 and k_cur > 0:
            dur_us = k_cur * true_ep_prof.prefill_layer_us
            sim_res = {
                "roi_us": dur_us,
                "prefill_us": dur_us,
                "decode_us": 0.0,
                "gate_wait_us": 0.0,
            }
        else:
            sim_res = sm.simulate_epoch(true_ep_prof, gate_pol, hw)

        start_us = now_us
        end_us = start_us + sim_res["roi_us"]
        now_us = end_us
        total_gate_wait_us += sim_res["gate_wait_us"]

        if k_cur > 0:
            sample_1l = sim_res["roi_us"] / k_cur
            cad_pre_1l_us = sample_1l if cad_pre_1l_us <= 0.0 else (0.75 * cad_pre_1l_us + 0.25 * sample_1l)
            if d_cur > 0 and cad_dec_us <= 0.0:
                cad_dec_us = 0.5 * sim_res["roi_us"]
        elif d_cur > 0:
            cad_dec_us = sim_res["roi_us"] if cad_dec_us <= 0.0 else (0.75 * cad_dec_us + 0.25 * sim_res["roi_us"])

        rem_p -= k_cur
        if rem_p == 0 and frag_done_us is None:
            frag_done_us = end_us

        itl_this = None
        tpot_viol = False
        if d_cur > 0:
            rem_d_steps -= 1
            step_idx += 1
            itl_this = end_us - last_token_commit_us
            last_token_commit_us = end_us
            itls_us.append(itl_this)
            tpot_viol = bool(tpot_slo_us > 0.0 and itl_this > tpot_slo_us)

        epochs.append({
            "epoch": epoch_idx,
            "p_layers": k_cur,
            "d_layers": d_cur,
            "gate_policy": gate_pol,
            "start_us": round(start_us, 3),
            "end_us": round(end_us, 3),
            "duration_us": round(sim_res["roi_us"], 3),
            "prefill_sub_us": round(sim_res["prefill_us"], 3),
            "decode_sub_us": round(sim_res["decode_us"], 3),
            "gate_wait_us": round(sim_res["gate_wait_us"], 3),
            "itl_us": round(itl_this, 3) if itl_this is not None else None,
            "tpot_violation": tpot_viol,
            "candidates": cand_scores,
        })
        epoch_idx += 1

    exec_p = sum(e["p_layers"] for e in epochs)
    exec_d = sum(e["d_layers"] for e in epochs)
    exec_d_steps = sum(1 for e in epochs if e["d_layers"] > 0)
    if (exec_p, exec_d_steps, exec_d) != (p_layers_total, decode_steps_total, decode_steps_total * d_layers_per_step):
        raise AssertionError(
            f"work conservation violated for {policy}: {(exec_p, exec_d_steps, exec_d)}"
        )

    commit_us = round(frag_done_us or now_us, 3)
    return {
        "policy": policy,
        "permuted_shift": permuted_shift if policy == "profile_permuted" else 0,
        "work": {
            "p_layers_total": exec_p,
            "decode_steps_total": exec_d_steps,
            "d_layers_total": exec_d,
        },
        "slos": {
            "tpot_slo_us": tpot_slo_us,
            "ttft_slo_us": ttft_slo_us,
        },
        "metrics": {
            "epochs": len(epochs),
            "episode_makespan_us": round(now_us, 3),
            "fragment_commit_us": commit_us,
            "ttft_p8_commit_us": commit_us,
            "ttft_met": bool(ttft_slo_us <= 0.0 or commit_us <= ttft_slo_us),
            "mean_itl_us": round(sum(itls_us) / len(itls_us), 3) if itls_us else 0.0,
            "max_itl_us": round(max(itls_us), 3) if itls_us else 0.0,
            "tpot_violations": sum(1 for e in epochs if e["tpot_violation"]),
            "total_gate_wait_us": round(total_gate_wait_us, 3),
            "action_trace": [(e["p_layers"], e["d_layers"], e["gate_policy"]) for e in epochs],
        },
        "epochs": epochs,
    }


def evaluate_b3_suite(
    report_path: Path,
    case_name: str = "long",
    *,
    tpot_slo_us: float = 106000.0,
    ttft_slo_us: float = 320000.0,
    permuted_shift: int = 2,
) -> dict:
    """Run all 10 B3 fixed-work episode policies + all non-identity permutations {1,2,3}."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    specs = {s["case"]: s for s in data["specs"]}
    by_case: dict[str, dict] = {}
    for r in data["rows"]:
        by_case.setdefault(r["case"], {})[r["arm"]] = r

    stage_prof = build_default_7b_stage_profile(cfg)
    calib = calibrate_compiler_descriptors_2p2d(report_path, stage_prof)
    hw = sm.ModelHardwareParams()
    base_spec = specs[case_name]
    oracle_prof = sm.profile_from_standalone(
        by_case[case_name]["prefill"], by_case[case_name]["decode"], base_spec, cfg
    )

    results = {}
    for pol in B3_POLICIES:
        results[pol] = replay_b3_fixed_work_episode(
            cfg,
            base_spec,
            pol,
            tpot_slo_us=tpot_slo_us,
            ttft_slo_us=ttft_slo_us,
            permuted_shift=permuted_shift,
            calib=calib,
            hw=hw,
            true_stage_profile=stage_prof,
            oracle_1l_profile=oracle_prof,
        )

    perm_by_shift = {}
    for sh in (1, 2, 3):
        perm_by_shift[f"shift_{sh}"] = replay_b3_fixed_work_episode(
            cfg,
            base_spec,
            "profile_permuted",
            tpot_slo_us=tpot_slo_us,
            ttft_slo_us=ttft_slo_us,
            permuted_shift=sh,
            calib=calib,
            hw=hw,
            true_stage_profile=stage_prof,
            oracle_1l_profile=oracle_prof,
        )["metrics"]

    return {
        "anchor_report": str(report_path),
        "anchor_case": case_name,
        "tpot_slo_us": tpot_slo_us,
        "ttft_slo_us": ttft_slo_us,
        "permuted_shift": permuted_shift,
        "mlir_verified": stage_prof["mlir_verified"],
        "verified_local_ms": stage_prof["verified_local_ms"],
        "profile_sha256": stage_prof["profile_sha256"],
        "calibration_2p2d": asdict(calib),
        "policies": {k: v["metrics"] for k, v in results.items()},
        "permuted_all_shifts": perm_by_shift,
        "full_traces": results,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 p82_episode_replay.py <stage_a_report.json> [moderate|long]")
        raise SystemExit(2)
    rp = Path(sys.argv[1])
    cname = sys.argv[2] if len(sys.argv) > 2 else "long"
    out = {
        "dual_mode_calibration": evaluate_dual_mode_archive(rp),
        "b3_episode_suite": evaluate_b3_suite(rp, cname),
    }
    print(json.dumps(out["dual_mode_calibration"]["blind_compiler"]["unseen_2p14d_and_4p28d"], indent=2))
    print(json.dumps(out["b3_episode_suite"]["policies"], indent=2))
