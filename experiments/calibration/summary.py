"""Check cross-component consistency and print a concise Markdown baseline."""
import argparse
import json
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def summarize(root):
    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    ace, ddr, pim = load("ace/report.json"), load("ddr/result.json"), load("pim/result.json")
    onednn, proj, serving = (load(f) for f in ("onednn/result.json", "projection/result.json",
                                              "serving/baseline.json"))
    require(len({ace["sha256"]["gem5.fast"], ddr["simulator_sha256"], pim["sha256"]["gem5.fast"],
                 proj["gem5_sha256"], serving["gem5_sha256"]}) == 1, "different gem5 binaries")
    require(len({a["sha256"].get("se_ace_pim.py") or a["sha256"]["se_exp2_pipeline_o3.py"]
                 for a in (ace, pim)} |
                {ddr["se_sha256"], serving["se_sha256"]}) == 1, "different inference runners")
    require(ace["passed"] and len(ace["sde"]) == 12 and
            sum(len(r["samples"]) for r in ace["cases"]) == 33, "incomplete ACE measurements")
    slopes = {r["chains"]: r["cycles_per_top"] for r in ace["cases"] if r["memory"] == "ddr5_4ch"}
    require(slopes == {1: 8, 2: 4, 4: 2, 8: 2}, "unexpected ACE throughput")
    require(len(pim["runs"]) == 11 and pim["measured_reduction_delta"] ==
            pim["expected_reduction_delta"] == 1248000, "PIM reduction check failed")
    require(onednn["output_sha256"] == proj["output_sha256"] and not onednn["bit_mismatches"]
            and onednn["verified_elements"] == proj["verified_elements"] == 32768
            and onednn["instruction_counts"]["TOP2BF16PS"] == 229376, "GEMM gate mismatch")
    lines = ["# ACE 与 DDR DIMM-PIM 基线", "",
             "本表使用 gem5 O3 单核 2 GHz，时长来自第一段 ROI 原始 tick。"
             "SDE 只检查指令与数值。默认 MatrixOP 配置下，1、2、4、8 条链的差分周期分别为 8、4、2、2。",
             "", "## 主机内存与单次投影", "",
             "| 两条主机通道 | 4 MiB 顺序读 GB/s | 依赖读 ns/次 | MLIR µs | LIBXSMM 含外部打包 µs | LIBXSMM 预打包 µs |",
             "|---|---:|---:|---:|---:|---:|"]
    for kind in ("ddr4", "ddr5"):
        rs = ddr["profiles"][kind]["cases"]
        require(len(rs) == 4, "missing DDR control")
        large = {r["pattern"]: r for r in rs if r["working_set_bytes"] == 4 << 20}
        row = proj["profiles"][kind+"_2ch"]
        require(all(row[n]["matrix_ops"] == 229376 for n in ("mlir", "pack", "prep")),
                "unequal projection work")
        lines.append(f"| {kind.upper()} | {large['stream']['dram_read_gbs']:.4f} | "
                     f"{large['chase']['ns_per_load']:.4f} | {row['mlir']['ticks']/1e6:.4f} | "
                     f"{row['pack']['ticks']/1e6:.4f} | {row['prep']['ticks']/1e6:.4f} |")
    lines += ["", "投影为 64×3584 乘 3584×512，无偏置。LIBXSMM 使用导出的 ACE1 内核。"
              "预打包对照不计输入转换。直接读取稠密激活的库内核和 oneDNN 仅有 SDE 证据。",
              "", "## 单条 PIM GEMV", "",
              "| 用例 | K × N | 整段 µs | 提交返回至就绪 µs | 就绪至回读返回 µs |",
              "|---|---|---:|---:|---:|"]
    for row in pim["runs"]:
        case = row["case"]
        require(row["guest"]["checked_outputs"] == case["n"] and
                all(not c["RefreshDeadlineMisses"] for c in row["channels_2_3"]), "PIM gate failed")
        lines.append(f"| {case['name']} | {case['k']} × {case['n']} | {row['roi_ticks']/1e6:.4f} | "
                     f"{row['post_to_ready']/1e6:.4f} | {row['ready_to_return']/1e6:.4f} |")
    lines += ["", "## 四请求等工作量对照", "",
              "| 用例 | 配对轮数 | 串行 µs | 交错 µs | 交错耗时变化 | 平均 TTFT µs 串行 / 交错 | 平均 TPOT µs 串行 / 交错 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    cases = serving["cases"]
    require(set(cases) == {"one_slot", "one_lane", "two_lanes", "prompt64", "prompt65"},
            "incomplete schedule controls")
    for name, row in cases.items():
        a, b = row["serial"], row["cross"]
        sa, sb = a["roi"]["ticks"], b["roi"]["ticks"]
        require(a["pim"]["roi_begin_tick"] == b["pim"]["roi_begin_tick"] and
                a["pim"]["detail_counters"] == b["pim"]["detail_counters"] and
                a["roi"]["matrix_ops"] == b["roi"]["matrix_ops"] and
                a["metrics"]["output_tokens"] == b["metrics"]["output_tokens"] == 10 and
                a["paired_epochs"] == 0 and (b["paired_epochs"] == 0) == (name == "one_slot")
                and row["ticks_saved"] == sa-sb, "unequal serving runs")
        def pair(field):
            return " / ".join(f"{r['metrics'][field]['mean']/1000:.2f}" for r in (a, b))
        lines.append(f"| {name} | {b['paired_epochs']} | {sa/1e6:.4f} | {sb/1e6:.4f} | "
                     f"{(sb/sa-1)*100:+.4f}% | {pair('ttft_ns')} | {pair('tpot_ns')} |")
    lines += ["", "正值表示交错耗时增加。两层合成模型使用固定到达时间，"
              "仅能验证这组配置下的基线。未测真实芯片或 7B 整网时延。"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    print(summarize(parser.parse_args().root))
