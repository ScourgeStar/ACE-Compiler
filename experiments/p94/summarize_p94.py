#!/usr/bin/env python3
"""Generate structured P94 ablation, hardware-counter attribution, and makespan summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    sde = json.loads((args.work_dir / "sde_verification.json").read_text(encoding="utf-8"))
    o3 = json.loads((args.work_dir / "p94_o3_results.json").read_text(encoding="utf-8"))["results"]
    by_name = {r["name"]: r for r in o3}

    mc_path = args.work_dir / "multicore_bench_report.json"
    if not mc_path.is_file():
        mc_path = args.work_dir / "multicore_bench/multicore_bench_report.json"
    mc = json.loads(mc_path.read_text(encoding="utf-8")) if mc_path.is_file() else {}

    solo_ablation = {}
    for m in (16, 32, 64):
        base = by_name[f"solo_1L_M{m}_B0_p93"]
        chain = []
        prev = base
        for v in ("B0_p93", "D1_datapath", "D12_frontend", "D123_loadbal", "D1234_full_coopt"):
            cur = by_name[f"solo_1L_M{m}_{v}"]
            chain.append({
                "variant": v,
                "roi_ms": cur["roi_ms"],
                "speedup_vs_B0_x": round(base["roi_ms"] / cur["roi_ms"], 4),
                "step_gain_pct": round((prev["roi_ms"] - cur["roi_ms"]) / prev["roi_ms"] * 100.0, 2),
                "total_reduction_pct": round((base["roi_ms"] - cur["roi_ms"]) / base["roi_ms"] * 100.0, 2),
                "qkv_ms": cur["qkv_ms"],
                "attn_o_ms": cur["attn_o_ms"],
                "ffn_ms": cur["ffn_ms"],
                "barrier_ms": cur["barrier_ms"],
                "avg_core_ipc": cur["avg_core_ipc"],
                "uop_cache_hit_rate": cur["uop_cache_hit_rate"],
                "matrix_op": cur["matrix_op"],
                "matrix_mov": cur["matrix_mov"],
                "l2_demand_misses": cur["l2_demand_misses"],
                "ddr_read_mib": cur["ddr_read_mib"],
                "ddr_write_mib": cur["ddr_write_mib"],
            })
            prev = cur
        solo_ablation[f"M{m}"] = chain

    m128_reuse = {}
    if "solo_1L_M128_D1234_wreuse" in by_name:
        m64_b0 = by_name["solo_1L_M64_B0_p93"]
        m64_opt = by_name["solo_1L_M64_D1234_full_coopt"]
        m128 = by_name["solo_1L_M128_D1234_wreuse"]
        m128_reuse = {
            "two_x_M64_B0_ms": round(2.0 * m64_b0["roi_ms"], 4),
            "two_x_M64_D1234_ms": round(2.0 * m64_opt["roi_ms"], 4),
            "M128_D1234_wreuse_ms": m128["roi_ms"],
            "per_64tok_equiv_ms": round(m128["roi_ms"] / 2.0, 4),
            "speedup_vs_2x_M64_B0_x": round((2.0 * m64_b0["roi_ms"]) / m128["roi_ms"], 4),
            "speedup_vs_2x_M64_D1234_x": round((2.0 * m64_opt["roi_ms"]) / m128["roi_ms"], 4),
            "two_x_M64_B0_ddr_read_mib": round(2.0 * m64_b0["ddr_read_mib"], 2),
            "two_x_M64_D1234_ddr_read_mib": round(2.0 * m64_opt["ddr_read_mib"], 2),
            "M128_D1234_ddr_read_mib": m128["ddr_read_mib"],
            "ddr_read_reduction_vs_2x_M64_B0_pct": round(
                (2.0 * m64_b0["ddr_read_mib"] - m128["ddr_read_mib"]) / (2.0 * m64_b0["ddr_read_mib"]) * 100.0, 2
            ),
        }

    coexec_1p7d = {}
    for tag in ("M16", "M32", "M64"):
        k_ser = f"coexec_1P7D_{tag}_B0_serial"
        k_crs = f"coexec_1P7D_{tag}_B0_cross"
        k_opt = f"coexec_1P7D_{tag}_D1234_cross"
        if k_ser in by_name and k_crs in by_name and k_opt in by_name:
            r_ser, r_crs, r_opt = by_name[k_ser], by_name[k_crs], by_name[k_opt]
            coexec_1p7d[tag] = {
                "B0_serial_ms": r_ser["roi_ms"],
                "B0_cross_ms": r_crs["roi_ms"],
                "D1234_full_8core_cross_ms": r_opt["roi_ms"],
                "speedup_vs_serial_x": round(r_ser["roi_ms"] / r_opt["roi_ms"], 4),
                "makespan_reduction_vs_serial_pct": round(
                    (r_ser["roi_ms"] - r_opt["roi_ms"]) / r_ser["roi_ms"] * 100.0, 2
                ),
                "makespan_reduction_vs_B0_cross_pct": round(
                    (r_crs["roi_ms"] - r_opt["roi_ms"]) / r_crs["roi_ms"] * 100.0, 2
                ),
                "B0_cross_prefill_ms": r_crs["prefill_ms"],
                "D1234_prefill_ms": r_opt["prefill_ms"],
                "D1234_decode_ms": r_opt["decode_ms"],
                "D1234_stolen_gu": r_opt["stolen_gu"],
                "B0_cross_ddr_read_mib": r_crs["ddr_read_mib"],
                "D1234_ddr_read_mib": r_opt["ddr_read_mib"],
                "B0_cross_ddr_write_mib": r_crs["ddr_write_mib"],
                "D1234_ddr_write_mib": r_opt["ddr_write_mib"],
            }

    makespan_4p28d = {}
    for tag in ("M16", "M32", "M64"):
        k_ser = f"makespan_4P28D_{tag}_B0_serial"
        k_crs = f"makespan_4P28D_{tag}_B0_cross"
        k_opt = f"makespan_4P28D_{tag}_D1234_cross"
        if k_ser in by_name and k_crs in by_name and k_opt in by_name:
            r_ser, r_crs, r_opt = by_name[k_ser], by_name[k_crs], by_name[k_opt]
            makespan_4p28d[tag] = {
                "B0_serial_ms": r_ser["roi_ms"],
                "B0_cross_ms": r_crs["roi_ms"],
                "D1234_full_8core_cross_ms": r_opt["roi_ms"],
                "speedup_vs_serial_x": round(r_ser["roi_ms"] / r_opt["roi_ms"], 4),
                "makespan_reduction_vs_serial_pct": round(
                    (r_ser["roi_ms"] - r_opt["roi_ms"]) / r_ser["roi_ms"] * 100.0, 2
                ),
                "makespan_reduction_vs_B0_cross_pct": round(
                    (r_crs["roi_ms"] - r_opt["roi_ms"]) / r_crs["roi_ms"] * 100.0, 2
                ),
                "B0_cross_prefill_ms": r_crs["prefill_ms"],
                "D1234_prefill_ms": r_opt["prefill_ms"],
                "D1234_decode_ms": r_opt["decode_ms"],
                "D1234_barrier_ms": r_opt["barrier_ms"],
                "D1234_stolen_gu": r_opt["stolen_gu"],
                "D1234_stolen_dn": r_opt["stolen_dn"],
                "B0_cross_ddr_read_mib": r_crs["ddr_read_mib"],
                "D1234_ddr_read_mib": r_opt["ddr_read_mib"],
                "B0_cross_ddr_write_mib": r_crs["ddr_write_mib"],
                "D1234_ddr_write_mib": r_opt["ddr_write_mib"],
            }

    makespan_2p28d_m128 = {}
    if "makespan_2P28D_M128_D1234_cross" in by_name:
        r_m128 = by_name["makespan_2P28D_M128_D1234_cross"]
        makespan_2p28d_m128 = {
            "D1234_2P28D_M128_cross_ms": r_m128["roi_ms"],
            "prefill_ms": r_m128["prefill_ms"],
            "decode_ms": r_m128["decode_ms"],
            "stolen_gu": r_m128["stolen_gu"],
            "ddr_read_mib": r_m128["ddr_read_mib"],
            "ddr_write_mib": r_m128["ddr_write_mib"],
        }
        if "M64" in makespan_4p28d:
            makespan_2p28d_m128["vs_4P28D_M64_B0_serial_reduction_pct"] = round(
                (makespan_4p28d["M64"]["B0_serial_ms"] - r_m128["roi_ms"])
                / makespan_4p28d["M64"]["B0_serial_ms"]
                * 100.0,
                2,
            )
            makespan_2p28d_m128["vs_4P28D_M64_B0_cross_reduction_pct"] = round(
                (makespan_4p28d["M64"]["B0_cross_ms"] - r_m128["roi_ms"])
                / makespan_4p28d["M64"]["B0_cross_ms"]
                * 100.0,
                2,
            )

    out = {
        "sde_all_passed": all(r["passed"] for r in sde),
        "sde_cases": len(sde),
        "multicore_sim_acceleration": mc,
        "solo_1L_4pillar_ablation": solo_ablation,
        "m128_weight_stationary_reuse": m128_reuse,
        "coexec_1P7D_full_8core": coexec_1p7d,
        "makespan_4P28D_full_8core": makespan_4p28d,
        "makespan_2P28D_M128_wreuse": makespan_2p28d_m128,
        "raw_o3_results": o3,
    }
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "raw_o3_results"}, indent=2))


if __name__ == "__main__":
    main()
