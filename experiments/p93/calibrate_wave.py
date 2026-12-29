"""Phase 5A clean 1L/1P7D calibration wave for P93 (CORUN4 + SOLO8, balanced Kb + stack prefault).

Strictly uses pos=448, B=2, KV=[1280,1280], L24 1L/7L controls only (never any 4P28D evaluation run).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.corun_joint import compile_corun_objects
from ace_compiler.framework import GEM5, OPT, SE, WIDE_DOORBELL, build, digest, open_bundle, read, require, write
from ace_compiler.stage_profile import BUCKET_ROWS
from ace_compiler.tensor_link import _elf, verify_linked_projections

MEM = 32 << 30
WIN = 14 << 30
ATTN_US_PER_WORKER_ELEM = 8.0 * 0.00203264792521909
MAPPING = [
    "--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
    "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
    "--pim-window-bytes", str(WIN), "--mem-size", "32GiB", "--num-cores", "9",
    "--private-l2", "--max-ticks", "4000000000000", "--pim-detail",
    "--pim-quantum-divisor", "8", "--pim-cacheable-io",
    "--pim-window-base", str(MEM - WIN),
]


def _case_args(mode7, m, p_count=1, d_count=7):
    return [mode7, str(m), "2", "1280", "448", "8", "1", "fused",
            "1", str(WIN), "0", "24", str(p_count), str(d_count), "1280,1280"]


def build_cases():
    cases = [dict(index=0, name="00_deconly_0p7d", tag="DECONLY", m=16,
                  args=_case_args("deconly", 16, 1, 7))]
    idx = 1
    for tag, pre_m, crs_m in (("CORUN4", "pre4cor", "crs4cor"),
                              ("SOLO8", "pre8sol", "crs8sol")):
        for m in BUCKET_ROWS:
            cases.append(dict(index=idx, name=f"{idx:02d}_{pre_m}_m{m}",
                              tag=tag, kind="preonly", m=m,
                              args=_case_args(pre_m, m, 1, 7)))
            idx += 1
            cases.append(dict(index=idx, name=f"{idx:02d}_{crs_m}_1p7d_m{m}",
                              tag=tag, kind="cross1p7d", m=m,
                              args=_case_args(crs_m, m, 1, 7)))
            idx += 1
    return cases


def compile_calib_driver(b, guest):
    modules = ("addressed_pim", "transformer_layer", "scheduler", "decode_progress",
               "nn_ops", "kv_pool", "doorbell", "tensor")
    flags = ["-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
             "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE",
             "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
             "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
             "-DACE_TENSOR_PARALLEL=4", "-DACE_FFN_TENSOR_PARALLEL=8",
             "-DACE_HAS_STAGE_PROFILE=1", "-DACE_CORUN_CALIB_DRIVER=1"]
    inputs = [ROOT / "experiments/placement/qwen7b_tp_driver.c",
              *(ROOT / f"runtime/ace_{m}.c" for m in modules), b / "model.o",
              *(folder / f"tensor_m{m}.o" for folder in (b, b / "corun") for m in BUCKET_ROWS),
              b / "ace_nn_ops_avx10.o"]
    cc = os.environ.get("ACE_X86_CC", "gcc")
    subprocess.run([cc, *flags, "-include", b / "placement.h", "-I", ROOT / "include", "-I", b,
                    *inputs, "-lm", "-o", guest], check=True)
    linked = {
        "CORUN4": verify_linked_projections(b / "corun", [guest], fused=True, symbol_suffix="_corun"),
        "SOLO8": verify_linked_projections(b, [guest], fused=True, symbol_suffix=""),
    }
    return dict(guest_sha256=digest(guest), linked=linked)


def prepare(calib_dir: Path, ace_opt: Path):
    calib_dir = calib_dir.resolve()
    calib_dir.mkdir(parents=True, exist_ok=False)
    b = calib_dir / "bundle"
    build(ROOT / "models/qwen2.5-7b.json", None, b, ace_opt,
          placement="shared", fast_runtime=True, skip_weights=True,
          tensor_parallel=4, ffn_tensor_parallel=8,
          tensor_auto_plan="balanced", tensor_fuse_siblings=True,
          tensor_movement_timing=True)
    cfg, plan, _ = open_bundle(b)
    _, child = compile_corun_objects(cfg, b, ace_opt.resolve(), plan)
    write(calib_dir / "corun_plan.json", child)
    guest = calib_dir / "qwen7b-tp-calib"
    drv = compile_calib_driver(b, guest)
    cases = build_cases()
    lengths = {len(" ".join(c["args"])) for c in cases}
    require(len(lengths) == 1, f"unequal calibration argv lengths: {lengths}")
    manifest = dict(version=1, cases=cases, driver=drv,
                    simulator_sha256=digest(GEM5), se_sha256=digest(SE), mapping=MAPPING)
    write(calib_dir / "cases_manifest.json", manifest)
    print(json.dumps(dict(calib_dir=str(calib_dir), cases=len(cases),
                          guest_sha256=drv["guest_sha256"]), indent=2))


def run_case(calib_dir: Path, index: int):
    calib_dir = calib_dir.resolve()
    manifest = read(calib_dir / "cases_manifest.json")
    case = manifest["cases"][index]
    require(case["index"] == index, "case index mismatch")
    guest = calib_dir / "qwen7b-tp-calib"
    require(digest(guest) == manifest["driver"]["guest_sha256"], "calibration guest changed")
    run_dir = calib_dir / "runs" / case["name"]
    run_dir.mkdir(parents=True, exist_ok=False)
    cmd = list(map(str, [GEM5, "-d", run_dir, SE, *MAPPING, guest, *case["args"]]))
    write(run_dir / "launch.json", dict(case=case, command=cmd,
                                        job=os.environ.get("SLURM_JOB_ID")))
    with (run_dir / "run.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    summary = read(run_dir / "summary.json")
    print(case["name"], summary["roi_us"], "us", flush=True)


def _parse_run(run_dir: Path):
    summary = read(run_dir / "summary.json")
    guest_path = run_dir / "guest.bin"
    lines = [x.split("ACE_TP_JSON ", 1)[1]
             for x in guest_path.read_text(errors="replace").splitlines()
             if "ACE_TP_JSON " in x]
    require(len(lines) == 1, f"missing ACE_TP_JSON in {run_dir}")
    guest = json.loads(lines[0])
    stats_text = (run_dir / "stats.txt").read_text(encoding="utf-8")
    roi = stats_text.partition("---------- Begin Simulation Statistics ----------")[2]
    roi = roi.partition("---------- End Simulation Statistics")[0]
    for ch in range(4):
        m = re.search(rf"^board\.memory\.mem_ctrl{ch}\.dram\.pimRefreshDeadlineMisses\s+(\d+)\s",
                      roi, re.M)
        require(m and int(m.group(1)) == 0, f"refresh deadline miss in {run_dir}")
    l2_misses = []
    for core in range(8):
        m = re.search(rf"^board\.cache_hierarchy\.l2caches{core}\.demandMisses::total\s+(\d+)\s",
                      roi, re.M)
        l2_misses.append(int(m.group(1)) if m else 0)
    return dict(summary=summary, guest=guest, guest_sha256=digest(guest_path),
                l2_demand_misses=l2_misses)


def _base_decode_7l_us(prof):
    # Matches ace_default_hw_stage_calib() at d_layers=7, B=2, kv_sum=2562.
    pim_bw = 371937.016684006
    pim_cmd = 1.05
    cpu_fix = 119.951244247638
    cpu_tok = 0.00362598768752595
    kv_sum = 2562.0
    pim_bytes = float(prof["decode"]["weight_bytes_per_layer"]) + \
        float(prof["decode"]["kv_bytes_per_token_per_layer"]) * kv_sum
    cmds = float(prof["decode"]["linear_cmds_per_microbatch"]) + \
        2.0 * float(prof["decode"]["kv_cmds_per_req"])
    d1l = (pim_bytes / pim_bw + cmds * pim_cmd) + (cpu_fix + 28.0 * kv_sum * cpu_tok)
    return 7.0 * d1l


def _attn_1l_us(prof, bidx, m, pos=448):
    b = prof["buckets"][bidx]
    attn_w = max(1, int(b["attn_groups"]) * int(b["tp_attn"]))
    tp = max(1, int(b["tp_attn"]))
    kv_heads_loc = max(1, int(prof["num_kv_heads"]) // tp)
    kv_ws = kv_heads_loc * (pos + m) * int(prof["head_dim"]) * 4
    spill = max(0.0, (kv_ws - 524288.0) / 524288.0)
    avg_kv = pos + 0.5 * m
    return ((m * int(prof["num_q_heads"]) * avg_kv) / attn_w) * \
        ATTN_US_PER_WORKER_ELEM * (1.0 + 0.05 * min(1.5, spill))


def fit(calib_dir: Path, out_json: Path):
    calib_dir = calib_dir.resolve()
    manifest = read(calib_dir / "cases_manifest.json")
    b = calib_dir / "bundle"
    solo_prof = read(b / "plan.json")["stage_profile"]
    corun_prof = read(calib_dir / "corun_plan.json")["stage_profile"]
    parsed = {c["name"]: _parse_run(calib_dir / "runs" / c["name"]) for c in manifest["cases"]}

    dec0 = parsed["00_deconly_0p7d"]
    require(dec0["guest"]["mode"] == "decode" and dec0["guest"]["d_count"] == 7,
            "invalid 0P7D deconly record")
    d_clean_7l = float(dec0["guest"]["decode_us"])
    decode_scale = d_clean_7l / _base_decode_7l_us(solo_prof)
    require(0.5 < decode_scale < 2.0, f"unexpected decode_time_scale {decode_scale}")

    kernels = {}
    l2_audit = {}
    idx = 1
    for tag, folder, prof, active_c in (("CORUN4", b / "corun", corun_prof, 4),
                                        ("SOLO8", b, solo_prof, 8)):
        by_m = {}
        for bidx, m in enumerate(BUCKET_ROWS):
            c_pre = manifest["cases"][idx]
            c_crs = manifest["cases"][idx + 1]
            idx += 2
            r_pre = parsed[c_pre["name"]]
            r_crs = parsed[c_crs["name"]]
            g_pre, g_crs = r_pre["guest"], r_crs["guest"]
            require(g_pre["mode"] == "prefill" and g_crs["mode"] == "cross" and
                    g_pre["m"] == m and g_crs["m"] == m and g_crs["gate_enabled"] == 0,
                    f"unexpected calibration mode for {tag} M{m}")

            # Check L2 miss uniformity across active FFN cores to confirm zero page-color thrashing.
            act_misses = r_pre["l2_demand_misses"][:active_c]
            med = sorted(act_misses)[len(act_misses) // 2]
            spread = (max(act_misses) - min(act_misses)) / max(1, med)
            l2_audit[f"{tag}_M{m}"] = dict(preonly_l2_misses=r_pre["l2_demand_misses"],
                                           cross1p7d_l2_misses=r_crs["l2_demand_misses"],
                                           active_spread_ratio=round(spread, 6))

            t_attn = _attn_1l_us(prof, bidx, m, 448)
            solo_p = float(g_pre["prefill_us"])
            solo_ffn = float(g_pre["ffn_us"])
            solo_gemm = solo_p - t_attn
            require(solo_gemm > solo_ffn > 0.0, f"invalid solo GEMM/FFN split for {tag} M{m}")

            cont_p = float(g_crs["prefill_us"])
            cont_d = float(g_crs["decode_us"])
            t_ovlp = min(cont_p, cont_d)
            t_ovlp_gemm = t_ovlp - t_attn
            require(t_ovlp_gemm > 1000.0, f"insufficient GEMM overlap in {tag} M{m}")

            p_loss = max(0.0, min(0.95, (cont_p - solo_p) / t_ovlp_gemm))
            d_loss = max(0.0, min(0.95, (cont_d - d_clean_7l) / t_ovlp_gemm))

            st = prof["buckets"][bidx]["stages"]
            w_gemm = (float(st["qkv"]["time_work"]) +
                      float(st["o_proj"]["time_work"]) +
                      float(st["ffn"]["time_work"]))
            w_ffn = float(st["ffn"]["time_work"])
            text_sha = _elf(folder / f"tensor_m{m}.o", relocatable=True)[2]

            by_m[str(m)] = dict(
                cases=[c_pre["name"], c_crs["name"]],
                guest_sha256=[r_pre["guest_sha256"], r_crs["guest_sha256"]],
                text_sha256=text_sha,
                solo_prefill_us=solo_p,
                solo_attn_est_us=round(t_attn, 6),
                solo_gemm_us=solo_gemm,
                solo_ffn_us=solo_ffn,
                shared_prefill_us=cont_p,
                shared_decode_us=cont_d,
                clean_decode_7l_us=d_clean_7l,
                overlap_us=round(t_ovlp, 6),
                overlap_gemm_us=round(t_ovlp_gemm, 6),
                gemm_work_per_us=w_gemm / solo_gemm,
                ffn_work_per_us=w_ffn / solo_ffn,
                prefill_loss=p_loss,
                decode_loss=d_loss,
            )
        kernels[tag] = by_m

    result = dict(
        version=1,
        source="p93:phase5a_pos448_1l_1p7d_controls",
        manifest_sha256=digest(calib_dir / "cases_manifest.json"),
        deconly_guest_sha256=dec0["guest_sha256"],
        clean_decode_7l_us=d_clean_7l,
        decode_time_scale=decode_scale,
        attn_us_per_worker_elem=ATTN_US_PER_WORKER_ELEM,
        family="BF16-3584-18944-28Q-4KV-128-CORUN4_SOLO8-balanced-DDR5-4ch-rank-qdiv8-private512",
        kernels=kernels,
        l2_page_color_audit=l2_audit,
    )
    write(out_json, result)
    print(json.dumps(dict(out=str(out_json), sha256=digest(out_json),
                          clean_decode_7l_us=d_clean_7l,
                          clean_decode_28l_est_us=round(4.0 * d_clean_7l, 3),
                          decode_time_scale=round(decode_scale, 6)), indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("calib_dir", type=Path)
    p_prep.add_argument("--ace-opt", type=Path, default=OPT)
    p_run = sub.add_parser("run-case")
    p_run.add_argument("calib_dir", type=Path)
    p_run.add_argument("index", type=int)
    p_fit = sub.add_parser("fit")
    p_fit.add_argument("calib_dir", type=Path)
    p_fit.add_argument("out_json", type=Path)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.calib_dir, a.ace_opt)
    elif a.cmd == "run-case":
        run_case(a.calib_dir, a.index)
    else:
        fit(a.calib_dir, a.out_json)
