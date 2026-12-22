# P5 跨请求调度的校准与性能基线

**默认保留单份 BF16 投影权重。** 先用固定 Cross 做对照，再评估切片与复制。当前最明确的收益来自在就绪请求之间并行推进 Prefill 和 Decode。自适应阈值、选择性副本和按轨迹挑选参数仍须分别证明增益。

## 证据范围

| 问题 | 数据与检查 | 可以得出的结论 |
| --- | --- | --- |
| 真实权重能否正确执行 | [官方 7B 四分片与 SDE 全量捕获](p5_quality.md)，28 层，两个短请求、3 个输出 token | 同一 TP4 归约下 456,192 个 logits 最大绝对误差 3.8147×10⁻⁵，372,736 个有效 KV 元素误差为零。尚无完整 7B 服务计时 |
| 增加 Prefill 核数能否掩盖 Decode | [7B 尺寸两层 O3 配对](p5_7b_pairs.json)，合成输入、256 词表，10 组配对运行和一个尾块 | 五对单批 Serial/Cross 加速 1.009× 至 1.046×。不能乘 14 后称为整机实测 |
| 并行在不同到达序列下是否有效 | [8 层 H256 GQA 缩放 Azure 窗口](P5_WINDOWS.md)，新增 15 组 O3，另列 3 组历史对照 | 新增五窗总时长加速 1.298×，达标 35/40 → 40/40。严格同分批的四窗加速 1.269×。六窗 Adaptive 与 Cross 派发相同 |
| K 与 B 如何联合选取 | [28 层 H128 MHA 训练](p5_depth28_train.json)和[独立验证](p5_depth28_test.json)，各 8 组 O3 | 选中 K4/B4。独立输入上相对固定 K2/B3 的总耗时减少 2.61%，P99 TPOT 增加 0.156 ms |
| 单矩阵收益能否相加 | [H64 四层复制实验](P5_REPLICA.md)，40 组原实验、2 组探索和 20 组新输入确认 | 直接按收益选副本在新输入上 0 胜 5 负，保护并发窗口后 4 胜 1 负，中位节省仅 0.177% |
| 调优能否泛化到其他轨迹 | [240 次解析训练与 12 组留出对照](P5_TRACE_TUNING.md)，7B 两层成本外推 | 以达标数为目标的选择在留出区间未稳定优于固定 K4/B4，暂不更换对照 |

共核对 107 组 O3 实验，其中 3 组 Azure 来自 P4 留存。该计数不含初跑失败批次、单元测试或解析回放。不同模型、不同测试目标之间不汇总加速比。

## 7B 尺寸两层计时

7B 形状为 D=3584，FFN=18944，28Q/4KV，每头 128 维。每层七个投影使用 466,092,032 B，28 层共 13,050,576,896 B，约 12.15 GiB。该数字不含嵌入、输出头、偏置、KV 及工作区。每个请求完成全部 Prompt 后才可进入 Decode。配对实验的另一个请求已有 128 行 KV，本轮追加后为 129 行。Prefill 输入为 M64、起始位置 0，每个计时区间恰有一次 Decode 批量。单独的 M16 运行只测 Prefill。

| Prefill + Decode | B | Serial ms | Cross ms | Serial / Cross | Cross 主机读 MiB | Cross 平均总线使用率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×4 + 1D | 1 | 55.718 | 55.030 | 1.0125× | 1,243 | 36.59% |
| 1×4 + 1D | 3 | 58.041 | 56.085 | 1.0349× | 1,244 | 35.9% |
| 2×4 + 1D | 1 | 47.447 | 47.026 | 1.0090× | 2,094 | 68.5% |
| 2×4 + 1D | 3 | 49.690 | 48.024 | 1.0347× | 2,096 | 67.2% |
| 2×4 + 1D | 4 | 51.254 | 48.990 | 1.0462× | 2,094 | 65.8% |

同为 B3 时，8P 的 Cross 比 4P 快约 14.4%，主机读量增加约 68%。两者使用不同核心预算。B4 在 8P 上的净耗时差为 2.264 ms，Prefill 标记与 PIM 活跃窗口的交集只有 0.103 ms。两项度量分别描述完整执行时间差与标记重合，无法将时间差全部归因于硬件重叠。主机阻塞计数允许对同一请求重复计数。通道报告中的主机与刷新等待是 rank 累计时间，不直接计入墙钟收益。

8P 的 M16 运行耗时 26.395 ms。实际仅前四个核各执行 3,641,344 个 MatrixOP，另四个为零，因此分析负载均衡时排除空闲核。该项替代了以 4P 的 26.246 ms 估算 8P 尾块的处理。

### 重测策略与通道检查

首次运行 11 项时，6 项发生 gem5 内部错误，含 MemWrite panic 和涉及 BaseCache、Rename 的崩溃。初跑的 5 份完整回执仅作[敏感性检查](p5_initial.json)。相同 ELF 在固定 46 字节的绝对可执行路径下完整重测 11 项，记录逐项验证。重叠的 5 项相对初跑的绝对耗时变化均小于 0.4%。对一个失败点的两种路径分别截断执行至 2.4×10⁹ ticks，均到达上限，未稳定复现故障。**根因仍未确认**。驱动在部分失败时保留成功记录，输出 `.incomplete.json` 并返回失败。

计时使用 gem5 X86 O3、2 GHz、每核私有 512 KiB L2、四通道 DDR5-4400、每通道 32 位、双 rank、每 rank 8 个 bank group 共 32 个 bank。BF16 输入和权重，FP32 累加。详细 DIMM-PIM 使用 rank 级命令、150 ns 启动、4 倍内部带宽系数、量子除数 8、可缓存 I/O、16 路归约与 20 ns KV 栅栏。两层计时分配 4 GiB，PIM 窗口 1.25 GiB。缩宽服务实验使用 2 GiB。所有计时都在工作区间内，排除分配、初始化及结果打印。

[通道审计](p5_channels.py)按回执重新读取首个 ROI 的原始统计。11 组两层、16 组缩宽和 18 组窗口共 180 份通道记录，逐通道提交数等于完成数。按两 rank × ROI ticks / 3,900,000 计算期望刷新数，观测偏差最大 1.602 次，低于每 rank 两次的区间边界容差。最大刷新启动延迟 137.257 ns，刷新超期 0，最大不可抢占量子 611.621 ns。两层配对每次有 58,261,504 个 MatrixOP、14+16B 条命令和 2B 次 KV 发布，每次发布 2,048 字节。复制实验的刷新和计数检查见独立报告。

## 等工作量的全深度缩宽实验

每组同时到达 5 个合成请求，Shared 权重，4P+1D，H128、FFN128、4Q/4KV、28 层，KV 实际预留 64 行。K 表示两次接纳 Decode 之间的 Prefill 层数，B 表示每次接纳的最大 Decode 请求数。训练 Prompt 长度为 8、16、23、32、64，生成长度为 48、34、20、6、1。测试 Prompt 长度为 14、19、31、38、53，生成长度为 51、36、21、9、2。两组使用不同生成种子。

[实验定义](p5_design.json)从输入独立推导工作量。训练 109 个输出 token、1,003,520 个 MatrixOP、358,306,816 个 PIM MAC，测试分别为 119、1,304,576、398,297,088。每组内部四种 K/B 的算术工作量相同，命令数随批次改变。同 K/B 的 Serial 与 Cross 逐轮核对请求 ID、有效行、层区间及 Decode 请求顺序，输出一致。

| 输入 | K/B | Serial ms | Cross ms | Serial / Cross | Cross P99 TTFT ms | Cross P99 TPOT ms | Cross P99 ITL ms | 达标 Serial → Cross |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 2/3 | 53.734 | 46.649 | 1.152× | 46.648 | 1.570 | 2.341 | 4 → 5 |
| 训练 | 2/4 | 53.459 | 46.948 | 1.139× | 46.947 | 1.521 | 1.663 | 4 → 5 |
| 训练 | 4/3 | 53.645 | 44.410 | 1.208× | 27.653 | 1.769 | 3.216 | 5 → 5 |
| 训练 | 4/4 | 53.316 | 44.103 | 1.209× | 29.290 | 1.458 | 2.098 | 5 → 5 |
| 独立 | 2/3 | 60.938 | 50.766 | 1.200× | 50.259 | 1.442 | 2.382 | 4 → 4 |
| 独立 | 2/4 | 60.736 | 51.060 | 1.190× | 50.550 | 1.417 | 1.766 | 4 → 4 |
| 独立 | 4/3 | 61.064 | 49.649 | 1.230× | 28.423 | 1.681 | 3.153 | 5 → 5 |
| 独立 | 4/4 | 60.779 | 49.442 | 1.229× | 30.835 | 1.598 | 2.363 | 5 → 5 |

[冻结决定](p5_locked.json)在测试计时启动前记录训练文件 SHA、基线和所选 K/B。先要求每条请求 TTFT≤50 ms 且 TPOT≤3 ms，再在合格的固定 Cross 中选总时长最短的配置。单 token 请求无需 TPOT 检查。TTFT 和 TPOT 的最近秩 P99 在这里等于样本最大值。ITL 为相邻输出 token 间隔。这些门槛只用于本组合成输入。

- 同 K4/B4 做 Serial 与 Cross 对照，独立组为 1.229×。以已并行的 K2/B3 为基线，调参得到 1.027×，TTFT 尾部下降 19.424 ms，TPOT 尾部增加 0.156 ms。不能叠加两种加速比。
- 训练的 152 个、测试的 158 个等工作量配对轮次均为 Cross 更快。轮次共享缓存和队列状态，不能当作 310 次独立试验。该数据没有支持额外的动态串并行切换阈值。
- [数值诊断](p5_depth_quality.json)中，TP4 SDE 对同顺序 NumPy 的 228 步完整输出均通过。测试请求 1 在 TP1 和 TP4 间第 5 步首次选词不同。让 TP1 参考沿用 TP4 已生成历史后，119 步仅此一步不同。各自自回归后有 47 步不同。调度时保持分片和归约次序固定。

## 编译器与解析模型

[53 行组合输入](p5_projection.py)沿用 P4 的 40 个独立 Decode 和 2 个尾块，再加入 11 项重测。部署推荐器仅在 Shared、专用 Decode、M64 且网格匹配时引入新配对系数。效率取同形状 Serial 减 Cross，再除以独立 Decode 和 Serial 剩余时间中的较小者，上限 1。B2 借用同网格 B3，1×4 B4 保留 P4 近似系数。系数在其他 KV 长度和切片上的适用性仍待测量。

M64、KV=129、5 槽、32 GiB 的均衡目标下，5 核推荐 1×4 K4/B4，9 核推荐 2×4 K2/B2。后一方案分值 396.68，K4/B4 为 396.97，差距不足 0.1%，且 B2 使用借用系数。因此**保留 K4/B4 为性能对照**，优先直接测量 B2。给 `--measured-only` 传入实际两层画像时，只允许未切片的同模型配对。缩宽模型的训练文件只能交给 `fit-cadence`。

保持 [P4 v2](P4_PROJECTION.md) 的到达率与假设重算 576 个场景，96 项改变。[差异归档](p5_projection_delta.json)可逐字节还原完整 JSON。以 DDR5、32 GiB、Conv 0.014 请求/秒为例，K4/B4 共享 1×4 的达标数由 179 变为 178，2×4 由 177 变为 181，每组 200 个请求。4K KV 预留下单份共享可用 79 槽，12.5% 选择性复制为 54 槽，双份隔离仅 17 槽。24 GiB 为容量分析点，双份隔离无法容纳。LPDDR5X 仅作带宽敏感性分析。该模型没有校准完整词表采样、切片边界及持续争用。

## 复现

在 Linux 项目根目录运行 `bash scripts/check_p5.sh`，可复算归档、两套轨迹实验与部署选择。加 `--o3` 会运行集成测试，包括重新编译、SDE 数值检查和 gem5 短请求回放，需要已配置的工具链。下方列出分步命令。新目录避免覆盖已验收数据。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1
p=experiments/placement
w=$(mktemp -d "$PWD/build/p5.XXXXXXXX")
python3 -B "$p/p5_channels.py"
python3 -B "$p/p5_cadence_report.py" score
python3 -B "$p/p5_projection.py" --out "$w/projection" --rerun
python3 -B -m ace_compiler recommend --config models/qwen2.5-7b.json \
  --shape-calibration "$w/projection/combined.json" --cores 9 --slots 5 \
  --rows 64 --kv 129 --memory-gib 32 --out "$w/analytical.json"
python3 -B -m ace_compiler recommend --config "$p/p5_7b_config.json" \
  --profile "$p/p5_7b_profile.json" --measured-only --cores 9 --slots 5 \
  --rows 64 --kv 129 --out "$w/two-layer.json"
python3 -B -m ace_compiler fit-cadence --config "$p/p5_depth28_config.json" \
  --design "$p/p5_design.json" --training "$p/p5_depth28_train.json" --out "$w/plan.json"
python3 -B -m ace_compiler build --config "$p/p5_depth28_config.json" \
  --deployment "$w/plan.json" --out "$w/bundle_shared_t4"
PYTHONPATH=tests/framework:$PYTHONPATH ACE_TEST_P5_CADENCE=1 python3 -B -m unittest -v \
  test_p5_pair_audit test_p5_cadence test_p5_depth_quality test_p5_quality \
  test_p5_windows test_p5_replica test_replica_windows test_p5_trace_tuning
```

新测量按先训练、冻结、再测试的次序执行。同一阶段保持源码与工具链不变。实验标识包含提交版本、工具和源码文件摘要。更换构建会产生新的实验目录。固定路径控制 ELF 的长度，仍需保持模型包与运行目录的相对层级，以使权重参数的字节长度一致。

```bash
python3 -B "$p/p5_cadence.py" --out "$w/depth" --split train --jobs 4
python3 -B "$p/p5_cadence_audit.py" --summary "$w"/depth/experiment-*/p5_depth28_train-*.json --out "$w/train.json"
python3 -B "$p/p5_cadence_report.py" freeze --train "$w/train.json" --out "$w/lock.json"
python3 -B "$p/p5_cadence.py" --out "$w/depth" --split test --jobs 4
python3 -B "$p/p5_cadence_audit.py" --summary "$w"/depth/experiment-*/p5_depth28_test-*.json --out "$w/test.json"
python3 -B "$p/p5_cadence_report.py" score --train "$w/train.json" --test "$w/test.json" --lock "$w/lock.json"
python3 -B "$p/bench_p4_7b_tp.py" --matrix long --jobs 4 --out "$w/paired" \
  --only 'cal_pair_(1x4|2x4)_b(1|3)_s128_(serial|cross)|cal_pair_2x4_b4_s128_(serial|cross)|cal_pre_2x4_m16_pos0'
python3 -B "$p/p5_pair_audit.py" "$w"/paired/experiment-*/long/p4_7b_tp_current-*.json --out "$w/verified"
```

保留原始目录时，使用 `p5_channels.py --receipts` 并传入含 `runs/` 的两层 long 目录、深度实验目录及两份 Azure 目录，可以核验原始文件与当前归档的一致性。新实验必须另存摘要并使用匹配的 `--archives` 目录。原始日志、二进制、模型权重和张量捕获均不随仓库分发。

## 性能优化的下一步

1. 优先测 M64、B2 的 4P 与 8P Serial/Cross，补 8P M32 及长前缀位置。保持相同工具链并做重复运行，先量化波动量级，再比较接近的候选。
2. 在超过私有 L2 的模型上固定相同容量，比较单份共享、分层交错、保留窗口的选择性复制以及双份隔离。分别报告主机读量、rank 等待、并发层范围和 SLO。
3. 在新的到达区间检验 TPOT 约束，保留固定 Cross 和 Serial 对照。完整 28 层 7B O3 服务与长序列任务质量仍属开放实验。
