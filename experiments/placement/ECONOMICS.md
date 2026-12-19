# 在相同容量下比较有效吞吐、成本与能量

[评估脚本](economics.py)接收 `replay(..., engine="gem5")` 的 `result.json`。回放使用同一模型与请求，改变权重放置、复制预算、运行顺序或可用内存。先验证输出与设备计数器，再计算下面的指标。单独的延迟分位数无法判断同一请求是否同时通过两项约束。

## 有效吞吐的口径

按请求计算首 token 延迟 TTFT，从请求到达到首个 token 发出，包含等待入队时间。对输出至少两个 token 的请求，TPOT 为首末 token 时间差除以间隔数。两者都不超过阈值的正常完成请求记为达标。单 token 请求只看 TTFT。取消的请求及其已经生成的 token 均不计入分子，其消耗的时间和能量保留在分母中。

* `goodput_rps` 与 `goodput_tokens_per_s` 分别用达标请求数及这些请求的全部输出 token 数除以回放观察时间 `execution.elapsed_ns`，包含空闲等待。
* `goodput_rps_per_gib` 使用客体配置的全部 GiB，包括分区内空闲容量。减少复制不会自动降低固定机器的购置成本。只有缩减装机容量、增加可接纳的请求或改善性能后，收益才会体现在相应指标中。
* `compare(base, candidate)` 检查模型名、权重来源类型、规范化请求文件摘要与 SLO 阈值。它分别报告总容量和通道数是否相同、已装 PIM 通道数是否相同、模拟器二进制是否相同。还应单独核对权重内容、数值输出、物理映射、时序和调参预算。小批合成请求只表示该有限窗口的结果。

可先用仓库内的[六请求回放记录](../../tests/framework/replay_gem5_result.json)检查取消处理。以下示例人为设置 TTFT 3 ms、TPOT 0.4 ms。共 3 个请求取消，剩余 3 个中有 2 个达标，共 3 个有效 token，约为 242.03 请求/s。

```bash
python3 -B experiments/placement/test_economics.py
python3 -B experiments/placement/economics.py tests/framework/replay_gem5_result.json \
    --ttft-ns 3000000 --tpot-ns 400000
```

## 成本平衡点和敏感性

令 G 为达标请求/s，C 为同口径购置成本。候选方案要达到与基线相同的 G/C，其总成本相对基线的上限为 `G_candidate / G_base`，对应 `break_even_cost_ratio`。基线 G 为零时比例为空。输入了两边的价格后，`candidate_cost_headroom` 为该成本上限减去候选实际建模成本，负值表示超过上限。

以下示例读取[校准基线](../calibration/README.md)在实验机留存的两组原始回放。示例阈值 5 ms、2 ms 下两组均有 4 个请求达标。交错执行 871.36 请求/s，串行 873.98 请求/s，平衡点为 0.9970。此处两者均采用原始双副本配置。该算例只用于演示评价方式。

```bash
raw=~/workspace/ACE-Compiler/build/calibrate.HCvo1HnS/suite/serving/two_lanes
python3 -B experiments/placement/economics.py "$raw/cross/result.json" \
    --baseline "$raw/serial/result.json" --ttft-ns 5000000 --tpot-ns 2000000
```

可在上述命令中加入 `--scenarios scenarios.json`。文件为数组，每项分别给出 `base` 与 `candidate` 的参数。下例用任意成本单位扫描两种候选 PIM 溢价，用于检验计算。数字均为假设，无硬件报价依据。正式实验应以实际配置报价或有来源的区间替换，并保持两边成本范围和计价单位一致。

```json
[
  {
    "base": {"pim_channels": 2, "prices": {"cpu": 10, "dram_per_gib": 2, "pim_per_channel": 3}},
    "candidate": {"pim_channels": 2, "prices": {"cpu": 10, "dram_per_gib": 2, "pim_per_channel": 0}}
  },
  {
    "base": {"pim_channels": 2, "prices": {"cpu": 10, "dram_per_gib": 2, "pim_per_channel": 3}},
    "candidate": {"pim_channels": 2, "prices": {"cpu": 10, "dram_per_gib": 2, "pim_per_channel": 6}}
  }
]
```

成本 = CPU 与平台固定成本 + DRAM 单价 × GiB + 每条已装 PIM 通道溢价 × 通道数。`pim_channels` 必须包含未使用的 PIM 硬件。DDR5 通道按当前模拟器中的 32 位子通道计，需将整条 DIMM 的溢价换算到相同粒度。

## 能量估算边界

价格和能量估计可各自省略，默认都输出空值。要估计能量，需启用 `pim_detail` 并保留同级 `gem5-{policy}/gem5/` 中的 `summary.json`、`config.ini` 与 `stats.txt`。脚本核对时间与容量，用[原始 ROI 计数器](../calibration/roi.py)读取物理突发字节。除 `pim_channels` 外，在所需场景中传入 `energy` 对象，包含下表全部系数。

| 参数 | 用途 |
|---|---|
| `cpu_w` | CPU、ACE 和缓存的平均功率 |
| `dram_w_per_gib` | 每 GiB DRAM 背景功率 |
| `pim_w_per_channel` | 每条已装 PIM 通道额外静态功率 |
| `dram_pj_per_byte` | 主机 DRAM 物理读写突发字节的动态成本 |
| `pim_burst_pj_per_byte` | PIM 内部对齐后突发 `pimBurstBytes` 的动态成本 |
| `pim_dq_pj_per_byte` | PIM 额外 DQ 传输字节 `DqTransferBytes` 的动态成本 |
| `pim_pj_per_mac` | 每次 PIM MAC 的算术成本 |

功率项乘完整 ROI 秒数，动态项乘各自计数并把 pJ 换算为 J。各系数必须覆盖互不重复的开销。不可把内存控制器入口流量、内部矩阵逻辑字节、KV 可见字节再加一次。ROI 比回放计时略长，包括边界指令，排除了初始化、权重复制和打包。若比较频繁模型切换，还需要另加启动和迁移成本。这里未单列其他芯片、刷新变化或独立归约能耗，所有结果均为给定系数下的估算。
