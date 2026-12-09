#!/usr/bin/env python3
"""Parse Exp 2 closed-loop gem5 O3 summary.json files into a structured Mode A/B/C report."""

import json
import sys
from pathlib import Path


def load(runs_dir: Path, tag: str) -> dict:
    p = runs_dir / tag / "summary.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def row(label: str, d: dict, base_ms: float = None) -> str:
    if not d:
        return f"| {label} | MISSING | - | - | - | - | - | - | - |"
    g = d.get("guest_metrics", {})
    r = d.get("roi_metrics", {})
    ms = d.get("roi_us", g.get("makespan_us", 0.0))
    ttft = g.get("prefill_ttft_us", 0.0)
    dec = g.get("decode_complete_us", 0.0)
    ace = g.get("ace_busy_us", 0.0)
    wait = g.get("barrier_wait_us", 0.0)
    rc = r.get("pim_row_conflicts_caused", 0.0)
    hb = r.get("host_pkts_blocked_by_pim", 0.0)
    sp = f"{base_ms / ms:.2f}x" if (base_ms and ms > 0) else "1.00x"
    return (
        f"| {label} | {ms:.1f} | {ttft:.1f} | {dec:.1f} | {ace:.1f} | {wait:.1f} | "
        f"{rc:.0f} / {hb:.0f} | **{sp}** |"
    )


def main():
    runs_dir = Path(sys.argv[1])
    out_md = Path(sys.argv[2])

    hdr = "| Policy / Placement | Makespan (us) | Prefill TTFT (us) | Decode End (us) | ACE Busy (us) | Barrier Wait (us) | RowConf / HostBlk | vs Serial |\n"
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"

    lines = ["# Exp 2 Report: Empirical Comparison of Heterogeneous Pipeline Modes (Mode A / B / C)\n"]
    lines.append("\nAll workloads run real MLIR-compiled `V4_full_fused` x86 ACEv1 Prefill kernels (Qwen2.5-7B `kv_proj` + `dense_proj`, 2 layers) on gem5 O3 with native `AcePimDoorbell` MMIO async dispatch and single-simulation physical DDR channel isolation.\n")

    # Part 1: DDR5-4ch Multi-Request Sweep
    lines.append("\n## 1. DDR5-4ch Multi-Request Regimes (Mode A vs Mode B vs Serial vs Shared DDR vs Adaptive Split)\n")
    for cfg, title in [
        ("1:1024", "Regime 1: Low-Batch Short-Context (`B=1, S=1024` — Fallback Boundary Test)"),
        ("2:4096", "Regime 2: Mid-Batch Mid-Context (`B=2, S=4096`)"),
        ("4:4096", "Regime 3: High-Batch Mid-Context (`B=4, S=4096`)"),
        ("2:16384", "Regime 4: Mid-Batch Long-Context (`B=2, S=16384` — Cross-Pool KV Stall & Balance Point)"),
        ("4:16384", "Regime 5: High-Batch Long-Context (`B=4, S=16384` — 1:1 ACE/PIM Crossover)"),
        ("8:16384", "Regime 6: Extreme PIM-Heavy (`B=8, S=16384` — Adaptive Asymmetric `1ch+3ch` Proof)"),
    ]:
        B, S = cfg.split(":")
        lines.append(f"\n### {title}\n")
        lines.append(hdr + sep)
        ser = load(runs_dir, f"ddr5_b{B}_s{S}_serial")
        base_ms = ser.get("roi_us", ser.get("guest_metrics", {}).get("makespan_us", 0.0))
        lines.append(row("`Serial-Hetero` (4ch full, no overlap)", ser, base_ms) + "\n")
        cpu = load(runs_dir, f"ddr5_b{B}_s{S}_cpu_only")
        if cpu:
            lines.append(row("`CPU-Only ACE` (no PIM baseline)", cpu, base_ms) + "\n")
        shr = load(runs_dir, f"ddr5_b{B}_s{S}_modeA_shared")
        if shr:
            lines.append(row("`Mode A (shared_ddr)` (naive unisolated 4ch)", shr, base_ms) + "\n")
        iso22 = load(runs_dir, f"ddr5_b{B}_s{S}_modeA_iso22")
        if iso22:
            lines.append(row("`Mode A (iso 2ch+2ch, direct KV)` (`0x3`/`0xC`)", iso22, base_ms) + "\n")
        st22 = load(runs_dir, f"ddr5_b{B}_s{S}_modeA_staged_iso22")
        if st22:
            lines.append(row("**`Mode A (iso 2ch+2ch, Epoch-Staged KV)`** (`0x3`/`0xC`)", st22, base_ms) + "\n")
        iso13 = load(runs_dir, f"ddr5_b{B}_s{S}_modeA_iso13")
        if iso13:
            lines.append(row("`Mode A (iso 1ch+3ch, direct KV)` (`0x1`/`0xE`)", iso13, base_ms) + "\n")
        st13 = load(runs_dir, f"ddr5_b{B}_s{S}_modeA_staged_iso13")
        if st13:
            lines.append(row("**`Mode A (adaptive 1ch+3ch, Epoch-Staged KV)`** (`0x1`/`0xE`)", st13, base_ms) + "\n")
        mb = load(runs_dir, f"ddr5_b{B}_s{S}_modeB_iso22")
        if mb:
            lines.append(row("`Mode B (isolated 2ch+2ch)` (Sub-Batch `2L` barriers)", mb, base_ms) + "\n")
        drb = load(runs_dir, f"ddr5_b{B}_s{S}_modeA_drb")
        if drb:
            lines.append(row("`Mode A (dual_row_buffer)` (HW upper bound)", drb, base_ms) + "\n")

    # Part 2: Mode C Single-User Long-Context Ablation
    lines.append("\n## 2. Single-User Long-Context Mode C Ablation (DDR5-4ch, `B=1`, Chunked Prefill + Zero-Repack KV Handoff + 1st Decode Token)\n")
    lines.append("| Context `S_prefix` | Policy | Total Latency (us) | Prefill TTFT (us) | Barrier Wait (us) | RowConf / HostBlk | vs Unfused / Shared |\n")
    lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | ---: |\n")
    for S in [4096, 16384]:
        unf = load(runs_dir, f"ddr5_s{S}_modeC_unfused_iso22")
        fus = load(runs_dir, f"ddr5_s{S}_modeC_fused_iso22")
        ushr = load(runs_dir, f"ddr5_s{S}_modeC_unfused_shared")
        shr = load(runs_dir, f"ddr5_s{S}_modeC_fused_shared")
        u_ms = unf.get("roi_us", unf.get("guest_metrics", {}).get("makespan_us", 0.0))
        for lbl, d in [
            ("`Mode C (unfused KV repack, static iso 2+2)`", unf),
            ("`Mode C (fused TCVT, static iso 2+2)`", fus),
            ("`Mode C (unfused KV repack, dynamic 4ch)`", ushr),
            ("**`Mode C (fused TCVT, dynamic 4ch)`**", shr),
        ]:
            if not d:
                continue
            g = d.get("guest_metrics", {})
            r = d.get("roi_metrics", {})
            ms = d.get("roi_us", g.get("makespan_us", 0.0))
            ttft = g.get("prefill_ttft_us", 0.0)
            wt = g.get("barrier_wait_us", 0.0)
            rc = r.get("pim_row_conflicts_caused", 0.0)
            hb = r.get("host_pkts_blocked_by_pim", 0.0)
            sp = f"{u_ms / ms:.2f}x" if (u_ms and ms > 0) else "1.00x"
            lines.append(f"| {S} | {lbl} | {ms:.1f} | {ttft:.1f} | {wt:.1f} | {rc:.0f} / {hb:.0f} | **{sp}** |\n")

    # Part 3: DDR4-2ch Cross-Generation Validation
    lines.append("\n## 3. DDR4-2ch Cross-Generation Validation (`1ch` Prefill `0x1` + `1ch` PIM `0x2`)\n")
    for cfg in ["2:16384"]:
        B, S = cfg.split(":")
        lines.append(f"\n### DDR4-2ch (`B={B}, S={S}`)\n")
        lines.append(hdr + sep)
        ser = load(runs_dir, f"ddr4_b{B}_s{S}_serial")
        base_ms = ser.get("roi_us", ser.get("guest_metrics", {}).get("makespan_us", 0.0))
        lines.append(row("`Serial-Hetero` (2ch full)", ser, base_ms) + "\n")
        lines.append(row("`Mode A (shared_ddr)` (unisolated 2ch)", load(runs_dir, f"ddr4_b{B}_s{S}_modeA_shared"), base_ms) + "\n")
        lines.append(row("`Mode A (iso 1ch+1ch, direct KV)` (`0x1`/`0x2`)", load(runs_dir, f"ddr4_b{B}_s{S}_modeA_iso11"), base_ms) + "\n")
        st11 = load(runs_dir, f"ddr4_b{B}_s{S}_modeA_staged_iso11")
        if st11:
            lines.append(row("**`Mode A (iso 1ch+1ch, Epoch-Staged KV)`** (`0x1`/`0x2`)", st11, base_ms) + "\n")
        lines.append(row("`Mode B (isolated 1ch+1ch)` (Sub-Batch `2L` barriers)", load(runs_dir, f"ddr4_b{B}_s{S}_modeB_iso11"), base_ms) + "\n")

    # Part 4: Verify physical channel isolation & Cross-Pool KV Writeback Backpressure elimination
    lines.append("\n## 4. Hardware Verification of Channel Isolation & Cross-Pool KV Writeback Backpressure Fix\n")
    lines.append("| Case | Per-Channel DRAM Read (KiB) | Per-Channel DRAM Write (KiB) | Row Conflicts | Host Pkts Blocked |\n")
    lines.append("| :--- | :--- | :--- | ---: | ---: |\n")
    for tag in [
        "ddr5_b2_s16384_modeA_shared",
        "ddr5_b2_s16384_modeA_iso22",
        "ddr5_b2_s16384_modeA_staged_iso22",
        "ddr5_b4_s16384_modeA_iso22",
        "ddr5_b4_s16384_modeA_staged_iso22",
        "ddr5_b4_s16384_modeA_iso13",
        "ddr5_b4_s16384_modeA_staged_iso13",
        "ddr5_b8_s16384_modeA_staged_iso13",
        "ddr4_b2_s16384_modeA_shared",
        "ddr4_b2_s16384_modeA_iso11",
        "ddr4_b2_s16384_modeA_staged_iso11",
    ]:
        d = load(runs_dir, tag)
        if not d:
            continue
        r = d.get("roi_metrics", {})
        rds = [round(x / 1024.0) for x in r.get("dram_read_bytes_per_ch", [])]
        wrs = [round(x / 1024.0) for x in r.get("dram_write_bytes_per_ch", [])]
        lines.append(
            f"| `{tag}` | `{rds}` | `{wrs}` | "
            f"{r.get('pim_row_conflicts_caused', 0):.0f} | {r.get('host_pkts_blocked_by_pim', 0):.0f} |\n"
        )

    out_md.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
