# ACE TOP2BF16PS 依赖延迟与吞吐校验

2026 年 12 月 19 日在 `13950hx` 的现用 gem5 O3 上，单链每条 TOP 耗时 8 周期，4 条独立链已达到每条 2 周期，增加到 8 条没有进一步降低。这个结论适用于纯寄存器循环。加载、打包、写回和真实层的吞吐需另测。

## 复现

```bash
cd ~/workspace/ACE-Compiler
source scripts/env_13950hx.sh
work="$(mktemp -d "$PWD/build/top.XXXXXXXX")"
python3 -B experiments/calibration/ace/run.py --out "$work/ace"
```

[脚本](run.py)通过 LLVM 24 ACEv1 汇编器生成四个固定指令序列，再与 [C 校验程序](probe.c) 静态链接。SDE 和 gem5 使用同一 ELF。报告位于 `$work/ace/report.json`。本次[留存报告](report.json)对应实验机的 `build/calibrate.HCvo1HnS/ace/final/`，每个运行子目录含配置、客体结果、日志、两段原始统计以及 ROI 标记。报告含模拟器、两个 runner、探针、源码与工具的 SHA-256。

## 验证方法

- 每个 TOP 将两组 BF16 乘积累加到 16 × 16 的 FP32 矩阵。输入为可精确表示的小整数，参考值为一次 BF16 配对结果乘每条链的操作数。最大累计值低于 2²⁴，FP32 加法保持精确。12 组 SDE 与 33 组 gem5 均对所有有效 TMM 的全部 256 个元素逐项验证，最大误差为 0。
- 每轮固定 32 条 TOP，依次循环写入 1、2、4 或 8 个 TMM。配置、装载、清零位于 WORKBEGIN 前，提取、存储和校验位于 WORKEND 后。预试发现裸标记可能导致首条 TOP 在统计复位前发射，因此在循环前增加一次 LFENCE。最终结果中 issued 与 committed MatrixOP 均等于目标数，提交的 MemRead、MemWrite、MatrixMov 均为零。指令取指和边界未完成的内存事务仍可能产生 DDR 流量。
- 统计取首个区间，要求两次读钟差、simTicks 和 numCycles × 500 ticks 相同。分别计算 1,024 → 4,096 和 4,096 → 16,384 条 TOP 的增量周期除以增量 TOP 数，消去每组固定开销。理论参照为 `max(opLat / 独立链数, issueLat / FU 数)`，假设执行单元可流水，前端供给充足。各段至多容许一个周期的端点差异，本次全部精确相等。
- 两个 runner 均为 2 GHz、单核 O3、64 个物理 tile 寄存器。独立 runner 使用 `configs/ace/se_o3.py --scope roi --cpu o3`，DDR4-2400 单通道，每通道 2 ranks，每 rank 8 个 x8 器件、4 组共 16 banks。推理 runner 使用 `se_exp2_pipeline_o3.py --placement isolated_ch --addressed-pim --pim-detail`，DDR5-4400 四通道 2+2，每通道 2 ranks，每 rank 4 个 x8 器件、8 组共 32 banks。探针没有提交 PIM 或 KV 命令。两者从 config.ini 复核实际 MatrixOP 延迟、发射间隔、流水标志、实例数和内存几何。

## 结果

默认配置为延迟 8 周期、发射间隔 2 周期、1 个流水单元。表中数值均为相邻两段一致的周期数。

| 独立链数 | DDR4 单通道，周期/TOP | DDR5 四通道，周期/TOP |
|---:|---:|---:|
| 1 | 8 | 8 |
| 2 | 4 | 4 |
| 4 | 2 | 2 |
| 8 | 2 | 2 |

在 DDR4 runner 中单独改变一个参数，延迟改为 12 后单链为 12 周期，间隔改为 4 后八链为 4 周期，单元数改为 2 后八链为 1 周期。由此确认参数能独立改变实测斜率。

每条 TOP 完成 512 个 MAC，按一次乘加两次浮点操作计。默认配置的纯寄存器上限为 256 MAC/周期，即 2 GHz 下 1.024 TFLOP/s。可在相同 O3 配置中以 `2 × committed MatrixOP / ROI cycles` 描述相对于该发射上限的利用率，前提是全部 MatrixOP 均为此类 TOP。包含填充行时还需分别计算有效工作量。该实验检验 gem5 内部时序与参数的一致性，缺少真实 ACE 硅片延迟与吞吐的独立观测。
