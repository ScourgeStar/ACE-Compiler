"""Generate Exp 1 calibration report and publication-ready SVG/CSV tables from gem5 O3 + DDR DIMM-PIM results."""

from __future__ import annotations
import csv
import json
import sys
from pathlib import Path


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    exp1a_dir = base / "exp1a"
    exp1b_dir = base / "exp1b"
    out_md = base / "EXP1_CALIBRATION_REPORT.md"

    lines = ["# Exp 1 Calibration Report: x86 ACE Prefill + DDR DIMM-PIM Decode\n"]

    # Part 1A
    exp1a_rows = []
    if exp1a_dir.exists():
        for s in sorted(exp1a_dir.glob("*/summary.json")):
            d = load_json(s)
            ga = d["guest_args"]
            op, m, n, k = ga[0], int(ga[1]), int(ga[2]), int(ga[3])
            km = int(ga[5]) if len(ga) >= 6 else 0
            rm = d["roi_metrics"]
            flops = 2.0 * m * n * k
            roi_ns = rm.get("roi_ns") or 0.0
            gflops = (flops / roi_ns) if roi_ns > 0 else 0.0
            dram_b = (rm.get("dram_read_bytes") or 0.0) + (rm.get("dram_write_bytes") or 0.0)
            bw = (dram_b / roi_ns) if roi_ns > 0 else 0.0
            exp1a_rows.append({
                "tag": s.parent.name,
                "dram": d["settings"]["dram"],
                "op": op,
                "M": m,
                "N": n,
                "K": k,
                "kv_mode": km,
                "cycles": rm.get("num_cycles") or 0.0,
                "roi_us": roi_ns / 1e3,
                "gflops": gflops,
                "rd_kib": (rm.get("dram_read_bytes") or 0.0) / 1024.0,
                "wr_kib": (rm.get("dram_write_bytes") or 0.0) / 1024.0,
                "bw_gb_s": bw,
                "row_hit_pct": rm.get("dram_read_row_hit_rate"),
                "avg_lat_ns": rm.get("dram_avg_acc_lat_ns"),
                "ipc": rm.get("ipc"),
            })

    if exp1a_rows:
        lines.append("## 1. Exp 1A: CPU ACE O3 Calibration (Qwen2.5-7B Real Shapes)\n")
        lines.append("| Case | DRAM | M | ROI Cycles | ROI (us) | GFLOP/s | DRAM Rd (KiB) | DRAM Wr (KiB) | Eff BW (GB/s) | Row Hit |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in exp1a_rows:
            rh = f"{r['row_hit_pct']:.1f}%" if r["row_hit_pct"] is not None else "N/A"
            lines.append(
                f"| `{r['tag']}` | `{r['dram']}` | {r['M']} | {r['cycles']:,.0f} | {r['roi_us']:.2f} | "
                f"{r['gflops']:.1f} | {r['rd_kib']:,.1f} | {r['wr_kib']:,.1f} | {r['bw_gb_s']:.2f} | {rh} |"
            )
        lines.append("")

        with (base / "exp1a_table.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(exp1a_rows[0].keys()))
            w.writeheader()
            w.writerows(exp1a_rows)

    # Part 1B
    exp1b_all = exp1b_dir / "exp1b_all.json"
    if exp1b_all.exists():
        rows = load_json(exp1b_all)
        lines.append("## 2. Exp 1B: Solo DDR DIMM-PIM Decode Calibration\n")
        lines.append("| Case | DRAM | Matrix/KV (MiB) | PIM Latency (us) | Eff PIM BW (GB/s) | CA Bus Cmds | DQ Transfer (KiB) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for name, d in rows.items():
            if not name.startswith("pim_solo_"):
                continue
            pim_us = d["pim_roi_ns"] / 1e3
            mat_b = d["pim_launch_info"].get("total_matrix_bytes", 0)
            eff_bw = (mat_b / d["pim_roi_ns"]) if d["pim_roi_ns"] > 0 else 0.0
            rm = d["roi_metrics"]
            lines.append(
                f"| `{name}` | `{d['settings']['dram']}` | {mat_b/(1024**2):.2f} | {pim_us:.2f} | "
                f"{eff_bw:.2f} | {rm.get('pim_ca_bus_cmds', 0):.0f} | {rm.get('pim_dq_transfer_bytes', 0)/1024:.1f} |"
            )
        lines.append("")

        lines.append("## 3. Exp 1B: Closed-Loop 2-Request Concurrent Overlap (ACE Prefill + DDR DIMM-PIM Decode)\n")
        lines.append("| Case | ACE (us) | PIM (us) | Makespan (us) | Serial (us) | Ideal (us) | Speedup vs Serial | Row Conflicts | Host Pkts Blocked |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for dram, half in (("ddr4_2ch", "ddr4_1ch"), ("ddr5_4ch", "ddr5_2ch")):
            solo_ace_key = f"pair_ace_solo_{dram}"
            if solo_ace_key not in rows:
                continue
            ace_solo = rows[solo_ace_key]["ace_roi_ns"] / 1e3
            iso_ace_path = exp1b_dir / f"iso_ace_{half}" / "summary.json"
            ace_iso = load_json(iso_ace_path)["ace_roi_ns"] / 1e3 if iso_ace_path.exists() else None
            for wl, solo_key in (("qproj", f"pim_solo_qproj_{dram}_m1"), ("gqa16k", f"pim_solo_gqa_{dram}_S16384")):
                if solo_key not in rows:
                    continue
                pim_solo = rows[solo_key]["pim_roi_ns"] / 1e3
                t_serial = ace_solo + pim_solo
                t_ideal = max(ace_solo, pim_solo)
                for mode in ("same_rank", "cross_rank", "cross_channel", "dual_row_buffer"):
                    k = f"pair_{wl}_{dram}_{mode}"
                    if k not in rows:
                        continue
                    d = rows[k]
                    ace_u = d["ace_roi_ns"] / 1e3
                    pim_u = d["pim_roi_ns"] / 1e3
                    mk_u = d["combined_makespan_ns"] / 1e3
                    spd = t_serial / mk_u if mk_u > 0 else 0.0
                    rm = d["roi_metrics"]
                    lines.append(
                        f"| `{k}` | {ace_u:.2f} | {pim_u:.2f} | {mk_u:.2f} | {t_serial:.2f} | {t_ideal:.2f} | "
                        f"**{spd:.2f}x** | {rm.get('pim_row_conflicts_caused', 0):.0f} | {rm.get('host_pkts_blocked_by_pim', 0):.0f} |"
                    )
                iso_pim_path = exp1b_dir / f"iso_pim_{wl}_{half}" / "summary.json"
                if ace_iso is not None and iso_pim_path.exists():
                    pim_iso = load_json(iso_pim_path)["pim_roi_ns"] / 1e3
                    mk_iso = max(ace_iso, pim_iso)
                    spd_iso = t_serial / mk_iso if mk_iso > 0 else 0.0
                    lines.append(
                        f"| `pair_{wl}_{dram}_isolated_channel` | {ace_iso:.2f} | {pim_iso:.2f} | {mk_iso:.2f} | {t_serial:.2f} | {t_ideal:.2f} | "
                        f"**{spd_iso:.2f}x** | 0 | 0 |"
                    )
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
