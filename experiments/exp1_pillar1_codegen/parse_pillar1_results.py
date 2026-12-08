#!/usr/bin/env python3
"""Parse gem5 O3 ROI stats for Pillar 1 ACE Codegen, Fusion & Instruction Scheduling Ablation."""

import re
import sys
from pathlib import Path


def parse_roi(stats_path: Path) -> dict:
    if not stats_path.exists():
        return {}
    text = stats_path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    if len(blocks) < 2:
        return {}
    roi = blocks[1].split("---------- End Simulation Statistics   ----------")[0]

    def g(pat):
        m = re.search(pat, roi, re.MULTILINE)
        return float(m.group(1)) if m else 0.0

    def s(pat):
        return sum(float(x) for x in re.findall(pat, roi, re.MULTILINE))

    sim_s = g(r"^simSeconds\s+([0-9eE.+-]+)")
    cycles = g(r"^board\.processor\.cores\.core\.numCycles\s+([0-9eE.+-]+)")
    ipc = g(r"^board\.processor\.cores\.core\.ipc\s+([0-9eE.+-]+)")
    insts = g(r"^board\.processor\.cores\.core\.commitStats0\.numInsts\s+([0-9eE.+-]+)")
    if insts == 0.0:
        insts = g(r"^board\.processor\.cores\.core\.committedInsts\s+([0-9eE.+-]+)")
    l1_hits = g(r"^board\.cache_hierarchy\.l1dcaches\.overallHits::total\s+([0-9eE.+-]+)")
    l1_miss = g(r"^board\.cache_hierarchy\.l1dcaches\.overallMisses::total\s+([0-9eE.+-]+)")
    l2_hits = g(r"^board\.cache_hierarchy\.l2cache\.overallHits::total\s+([0-9eE.+-]+)")
    l2_miss = g(r"^board\.cache_hierarchy\.l2cache\.overallMisses::total\s+([0-9eE.+-]+)")
    dram_rd = s(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesRead::total\s+([0-9eE.+-]+)")
    dram_wr = s(r"^board\.memory\.mem_ctrl\d*\.dram\.bytesWritten::total\s+([0-9eE.+-]+)")

    l1_hr = (100.0 * l1_hits / (l1_hits + l1_miss)) if (l1_hits + l1_miss) > 0 else 0.0
    l2_hr = (100.0 * l2_hits / (l2_hits + l2_miss)) if (l2_hits + l2_miss) > 0 else 0.0
    return {
        "us": sim_s * 1e6,
        "cycles": cycles,
        "ipc": ipc,
        "insts": insts,
        "l1_hr": l1_hr,
        "l1_miss": l1_miss,
        "l2_hr": l2_hr,
        "l2_miss": l2_miss,
        "rd_kib": dram_rd / 1024.0,
        "wr_kib": dram_wr / 1024.0,
    }


def fmt_row(label, d, flops, base_us=None):
    if not d:
        return f"| {label} | MISSING | - | - | - | - | - | - | - |"
    gf = (flops / (d["us"] * 1e3)) if d["us"] > 0 else 0.0
    sp = f"{base_us / d['us']:.2f}x" if (base_us and d["us"] > 0) else "1.00x"
    return (
        f"| {label} | {d['us']:.1f} | {gf:.1f} | {d['ipc']:.2f} | "
        f"{d['insts']/1e6:.2f}M | {d['l1_hr']:.1f}% | {d['l2_hr']:.1f}% | "
        f"{d['rd_kib']:.0f} / {d['wr_kib']:.0f} | **{sp}** |"
    )


def main():
    runs_dir = Path(sys.argv[1])
    out_md = Path(sys.argv[2])
    hdr = "| Variant | ROI (us) | GFLOP/s | IPC | Committed Insns | L1D Hit | L2 Hit | DRAM Rd/Wr (KiB) | Speedup |\n"
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"

    lines = ["# Pillar 1 Controlled Ablation Report: ACE Codegen, Fusion & Instruction Scheduling\n"]

    for dram, dtitle in [("ddr5_4ch", "DDR5-4ch"), ("ddr4_2ch", "DDR4-2ch")]:
        lines.append(f"\n## Suite A: Dynamic On-Demand Packing ({dtitle}, M=64, N=512, K=512, Row-Major A & W)\n")
        lines.append(hdr + sep)
        flops_a = 2 * 64 * 512 * 512
        d0 = parse_roi(runs_dir / f"dynpack_{dram}_V0_scalar/stats.txt")
        base_a = d0.get("us")
        lines.append(fmt_row("`V0_scalar` (Scalar on-demand pack, unscheduled)", d0, flops_a, base_a) + "\n")
        lines.append(fmt_row("`V1_tilemovcol` (+ACE `TILEMOVCOL+TILEMOVROW` + Pad)", parse_roi(runs_dir / f"dynpack_{dram}_V1_tilemovcol/stats.txt"), flops_a, base_a) + "\n")
        lines.append(fmt_row("`V3_swp_pf` (+2x K-Unroll SWP + Interleave + `PREFETCH_T0`)", parse_roi(runs_dir / f"dynpack_{dram}_V3_swp_pf/stats.txt"), flops_a, base_a) + "\n")

        lines.append(f"\n## Suite B: Qwen2.5-7B `kv_proj` Serving Mode 5-Step Ablation ({dtitle}, M=64, N=512, K=3584, Offline VNNI-2 W + Dynamic A)\n")
        lines.append(hdr + sep)
        flops_b = 2 * 64 * 512 * 3584
        b0 = parse_roi(runs_dir / f"kv_{dram}_V0_base/stats.txt")
        base_b = b0.get("us")
        lines.append(fmt_row("`V0_base` (Scalar A pack, unpadded, unscheduled, FP32)", b0, flops_b, base_b) + "\n")
        lines.append(fmt_row("`V1_tilepack_cache` (+`TILEMOVCOL` A pack + AntiAlias Pad + Snake)", parse_roi(runs_dir / f"kv_{dram}_V1_tilepack_cache/stats.txt"), flops_b, base_b) + "\n")
        lines.append(fmt_row("`V2_swp_interleave` (+2x K-Unroll SWP & Load/TOP Interleave)", parse_roi(runs_dir / f"kv_{dram}_V2_swp_interleave/stats.txt"), flops_b, base_b) + "\n")
        lines.append(fmt_row("`V3_swp_prefetch` (+Distance-Aware `PREFETCH_T0`, pfDist=8)", parse_roi(runs_dir / f"kv_{dram}_V3_swp_prefetch/stats.txt"), flops_b, base_b) + "\n")
        lines.append(fmt_row("`V3_unfused_repack` (V3 + separate host PIM KV repack)", parse_roi(runs_dir / f"kv_{dram}_V3_unfused_repack/stats.txt"), flops_b, base_b) + "\n")
        lines.append(fmt_row("**`V4_full_fused`** (+`TCVTROWPS2BF16L/H+VORPS` Direct PIM KV)", parse_roi(runs_dir / f"kv_{dram}_V4_full_fused/stats.txt"), flops_b, base_b) + "\n")

        lines.append(f"\n## Suite C: ACE-Specific General Linear Operator Fusion ({dtitle}, M=64, N=512, K=1024)\n")
        lines.append(hdr + sep)
        flops_c = 2 * 64 * 512 * 1024
        c1u = parse_roi(runs_dir / f"lin_bf16_{dram}_unfused/stats.txt")
        c1f = parse_roi(runs_dir / f"lin_bf16_{dram}_ace_fused/stats.txt")
        lines.append(fmt_row("`Linear+Bias+Res->BF16` Unfused (GEMM + host add/cvt)", c1u, flops_c, c1u.get("us")) + "\n")
        lines.append(fmt_row("**`Linear+Bias+Res->BF16` ACE Fused** (`TILEMOVROW` seed + `TCVTROWPS2BF16`)", c1f, flops_c, c1u.get("us")) + "\n")
        c2u = parse_roi(runs_dir / f"lin_relu_{dram}_unfused/stats.txt")
        c2f = parse_roi(runs_dir / f"lin_relu_{dram}_ace_fused/stats.txt")
        lines.append(fmt_row("`Linear+Bias+Res+ReLU` Unfused (GEMM + host add/relu)", c2u, flops_c, c2u.get("us")) + "\n")
        lines.append(fmt_row("**`Linear+Bias+Res+ReLU` ACE Fused** (`TILEMOVROW` seed + AVX10.2 `VMINMAXPS`)", c2f, flops_c, c2u.get("us")) + "\n")

    out_md.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
