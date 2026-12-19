# DDR DIMM-PIM 刷新与共享通道回归

这组测试检查一个问题。长 GEMV 和 CPU 的连续访存同时发生时，控制器能否按原定周期刷新，并且让双方都取得进展？

## 复现

使用打过 0010 和 0011 的 X86 gem5，在 ACE-Compiler 根目录运行。默认读取相邻目录的 `../gem5/build/X86/gem5.fast`。输出目录必须是新的，以免覆盖旧实验。可用 `--gem5` 和 `--guest` 显式指定二进制文件。

```bash
EXP2_BUILD_DIR="$PWD/build/refresh-guest" \
  bash experiments/exp2_pipeline_modes/run_exp2_modes.sh --sde-only
python3 tests/refresh/check_refresh.py \
  --guest build/refresh-guest/exp2_gem5_elf \
  --out build/refresh-projections --summary build/projections.json
python3 tests/refresh/check_refresh.py --full-layer \
  --guest build/full_graph/qwen25_full_gem5 \
  --out build/refresh-qwen --summary build/qwen.json
```

第二个命令检查五组 Exp2 代表性投影。第三个命令需要现有的 Exp4 标量版 Qwen 单层客体。对已有结果添加 `--audit` 可以跳过仿真。生成新摘要时请使用当次运行的模拟器、客体和配置脚本，以保证 SHA-256 对应真实输入。

## 提交与计时

- 每个独立的 rank 按先进先出处理命令。软件指定逻辑分片数和片间空隙。控制器根据刷新周期、刷新时间、预充电时间和活动 rank 数进一步拆分。软硬件两类计数分别为 `pimChunksCompleted` 和 `pimQuantaCompleted`，各自按 rank 求和。额外分片不重复收取逻辑分片间的空隙。
- 单个小片必须在下一次刷新准备事件前完成。调度器先核算命令总线、预充电、数据总线和计算时间，不够则把机会留给刷新。控制器保留原定到期时刻。若一次刷新结束已侵入下一次准备窗口，模拟器保留失败检查。
- 单行缓冲区模式在接收小片前先排空已发 CPU 请求。小片之间若有主机等待，则开放一次调度窗口。用 `pimHostTurns` 记录机会数，用 `hostPktsBlockedByPim` 记录调度检查受阻的次数，后者可能重复计入同一个请求。
- 测试只解析第一个工作区间。逐通道核查实际刷新次数与区间长度除以 `tREFI` 的差，每个 rank 最多容许两个跨边界事件。还核查逻辑分片、矩阵字节、MAC 和广播／回传字节守恒，并拒绝 DRAMPower 的 bank 警告、缺失统计及相同 DDR 代际下不同硬件参数的比较。

## 解释结果

`projection_results.json` 包含 DDR4 和 DDR5 的共享、隔离运行与额外的 DDR5 长任务压力测试。`qwen_results.json` 使用相同的标量版 Qwen2.5-7B 单层、64 条 Decode 请求、每条上下文 16,384 个 token，对比串行、共享和 2+2 通道隔离后复制 KV 三种策略。用 `roi_ticks` 比较总耗时。部分客体输出的 `makespan_us` 可能未计入末尾的 KV 发布。

两组客体都提交 BF16 形状描述符。CPU 真实执行 ACE 指令，PIM 侧模拟时序。模型将输入和返回合并为一次数据总线占用，计入命令带宽和 rank 争用。它使用按带宽和峰值算力计算的服务时间，尚未逐条模拟内部 bank 操作。未测 PIM 数值、缓存一致性开销、服务端请求延迟或真实硬件功耗。

## 检查张量能否驻留

`capacity.py` 从模型 JSON 读取稠密 GQA 模型的维度。以字节为单位，令 D 为隐藏维度，Q 和 K 分别为查询头数与 KV 头数乘以头维度，I 为 FFN 中间维度，L 为同时驻留的不同层数，B 为独立请求数，S 为每条请求已有的历史长度，G 为额外保留的生成 KV 数。

- BF16 投影权重占用 `2 × L × D × (2Q + 2K + 3I)`，包含 Q、K、V、O、Gate、Up 和 Down。批内请求共用权重。
- BF16 KV 占用 `4 × L × B × K × (S + G)`。每个位置各有一份 K 和 V。这里按独立请求计算，没有前缀共享。
- 预算取自客体实际映射的地址范围。gem5 会提示器件标称容量与该范围不一致。共享模式假设 CPU 和 PIM 可共用一份权重。隔离模式按等容量通道分配两个池，分别检查 PIM 池的权重加 KV 和主机池的第二份权重。脚本会核对各活动通道的地址映射。

三组 Qwen 原始描述符每条请求读取 16,384 个已有位置，未写入新生成的 KV，故摘要记录 G=0。单层七个权重矩阵共 466,092,032 B，64 条请求的 KV 共 2,147,483,648 B。两者之和与 PIM 内部扫描计数一致。

| 策略 | PIM 可用字节 | 权重与 KV 最少字节 | 结论 |
| --- | ---: | ---: | --- |
| 串行、共享 | 3,221,225,472 | 2,613,575,680 | 下限可容纳，余 607,649,792 B |
| 2+2 隔离 | 1,610,612,736 | 2,613,575,680 | 缺 1,002,962,944 B |

若每条请求再保留一个生成位置，单层再需 131,072 B。若 28 层同时驻留且 G=0，投影与 KV 的下限为 73,180,119,040 B。这些估计未计入偏置、归一化、工作区、新请求的 Prefill KV、地址对齐、嵌入和输出层开销。

`shape_only` 允许容量超限的时序回归，报告 `lower_bound_fits`。`executable` 在任一池不足时返回非零退出码。通过下限检查只说明列出的张量可按字节预算排布，实际分配仍需单独验证。两个模式均将 `actual_residency_verified` 设为 `false`。容量不足的隔离组仅供研究争用和刷新，不应直接作为可部署的加速比。

```bash
python3 -B -m unittest discover -s tests/refresh -p 'test_*.py' -v
python3 tests/refresh/capacity.py --batch 64 --context-tokens 16384 \
  --generated-tokens 0 --resident-layers 1 --budget-bytes 3221225472 \
  --channels 4 --pim-channels 2 --execution shape_only
```

可把最后一行改为 `--channels 4 --pim-channels 4 --execution executable` 检查共享池，或保留两个 PIM 通道并改用 `executable` 复现容量拒绝。
