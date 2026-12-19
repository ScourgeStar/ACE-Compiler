# 跨请求 ACE Prefill 与 DDR-PIM Decode

本实验检查一个具体的执行顺序。请求 A 读完全部提示词并产生首 token 后，ACE 开始请求 B 的 Prefill。PIM 用 A 的历史 KV 和上一个生成 token 推进 A 的 Decode。每次只把两个不同请求配在一起。A 完成后释放的槽位交给请求 C 使用。

## 最小工作负载

| 阶段 | ACE 与主机 | PIM 与主机 |
|---|---|---|
| 填充流水线 | A 的前 64 行及末 5 行，发布 KV 并选出第 1 个 token | 空闲 |
| 第一轮交错 | B 的前 64 行及末 5 行 | A 的第 2、3 个 token |
| 第二轮交错 | C 的前 64 行及末 19 行 | B 的第 2、3 个 token |
| 排空流水线 | 无新请求 | C 的第 2、3 个 token |

三条请求同时到达。每条生成 3 个 token，其中首 token 来自最终 Prefill logits，随后两次执行 Decode。总计 6 块 Prefill、6 步 Decode、4 次跨请求配对。221 个有效输入 token 使用 384 行投影，163 行为填充。填充行不进入 KV、因果注意力或采样。末次生成的 token 未继续用作输入，最终各保存 71、71、85 行 KV。

[模型配置](../../models/llama-tiny-cross.json)为两层无偏置的 Llama，D=128，FFN=384，8 个 Q 头、4 个 KV 头、每头 16 维，词表 2048，输入与输出共享嵌入。使用确定性的 token ID 流，无文本分词。可选的本地 BF16 检查点只用于数值验证，未核实训练来源或语言质量。仓库不包含权重。默认生成可复现的非均匀合成权重。

## 如何复现

在 13950hx 的 ACE-Compiler 根目录运行。需要支持 ACEv1 的 llc、MLIR 22、Intel SDE、GCC 和含 NumPy 的 Python 3.11 或更新版本。gem5 需使用[补丁 0001 至 0012](../../third_party/gem5-patches/README.md)。以下命令为实验机准备环境，已有 NumPy 的环境可以跳过条件分支。

```bash
source scripts/env_13950hx.sh
if ! python3 -c 'import numpy' 2>/dev/null; then
  np="$ACE_WORKSPACE/ace_multirequest_20261201/analysis-deps/root/usr/lib"
  export PYTHONPATH="$np/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$np/x86_64-linux-gnu:$np/x86_64-linux-gnu/blas:$np/x86_64-linux-gnu/lapack${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export OPENBLAS_NUM_THREADS=1
ACE_COMPILER_BUILD_DIR="$PWD/build/ace-schedule" bash scripts/build_ace_compiler.sh
python3 -B tests/cross_request/run.py
```

最后一条命令默认在新的 `build/cross-*` 目录验证串行和并行的 SDE 输出。指定 `--gem5` 后继续跑两组完整校验和两组计时仿真。可用 `--ace-opt`、`--simulator` 指定其他构建。以下示例用实验机已有检查点和相邻目录的 gem5。去掉 `--model` 及路径即可用合成数据跑相同测试。

```bash
out="build/cross-check-$(date +%Y%m%d-%H%M%S)"
taskset -c 16-31 python3 -B tests/cross_request/run.py --gem5 --jobs 4 \
  --model "$ACE_WORKSPACE/ace-checkpoint-oracle.EOMovE/model" --out "$out"
python3 -B tests/cross_request/audit.py "$out" --gem5
```

输出目录必须是新路径。归档保留 `manifest.json`、编译计划、优化后的 MLIR、二进制输出、gem5 各目录的配置、时间和统计。复核命令重新检查原始文件并更新该目录的 `results.json`。SDE 不提供有效时序。

## 执行与核对

- [编译器](../../lib/Transforms/ACEHeteroPasses.cpp)在模块中检查七个投影的输入与输出维度。一次求解产生相同的调度计划。[编译脚本](../schedule/emit_plan.py)把同一份优化后 IR 导出为 `plan.h` 和 `plan.json`，并送入 LLVM 生成 ACE 机器码。驱动据此选择策略、通道及发布方式，在 6 块 × 2 层 × 7 次投影后核对 84 次计划和访存回调。回调记录计划和计数，未进行在线重调度。
- [Prefill](../../runtime/ace_transformer_layer.c)跨块保留 RoPE 后的 K 和融合写出的 V。每层各用一份有序前缀，按有效行屏蔽未来位置。[驱动](driver.c)在最后一块完成后将 KV 复制到不可缓存窗口并发布。请求代号与层号共同标识 KV，复用前必须确认旧请求已全部完成。
- [Decode](../../runtime/ace_decode_progress.c)通过[地址接口](../../runtime/ace_addressed_pim.c)提交 Q、K、V，主机旋转并追加 KV，每个 Q 头执行 QK、主机 softmax、PV，然后执行 O、Gate、Up 和 Down。主机执行归一化、残差、激活和贪心采样。每层 7 + 8 × 2 = 23 条命令，共 276 条。输入与权重为 BF16，累加和返回为 FP32。每次最多一条逻辑命令在途。
- [NumPy 参考](oracle.py)独立处理整段未分块前缀，按相同的 BF16 舍入与浮点累加顺序计算，每次反馈自己的贪心结果。完整校验要求两个策略、SDE 和 gem5 的记录逐字节相同，并与参考逐值比较。计时版跳过验证专用的 KV 回读，仍核对输入、全部 token 和 logits。两版都包含真实复制、发布、生成、释放和采样，均将权重准备和文件读写放在工作区间外。
- [地址复核](mapping.py)从分配顺序独立计算 64 B 交织下的矩阵物理归属。[统计复核](audit_gem5.py)只读首个 WORKBEGIN 到 WORKEND 区间，逐通道检查任务数、MAC、矩阵字节、输入广播、部分和回传、刷新间隔和最长不可抢占时间。

## 2026-12-18 的复测

[检查点结果](checkpoint_results.json)记录编译器、模拟器、客体与权重摘要。[合成权重 SDE 结果](synthetic_sde.json)可在无检查点的环境复核。实验机的原始输出分别在 `build/cross-checkpoint-v3` 和 `build/cross-synthetic-v3`。

最终使用 gem5 26 X86 O3 单核 2 GHz，512 KiB L2，一个 ACE MatrixOP 单元，延迟 8 周期、发射间隔 2 周期。DDR5-4400 共四个通道，每通道两个 rank，每 rank 有 32 个 bank、8 个 bank group。每 rank 假设 128 GFLOP/s、4 倍内部带宽、150 ns 启动、120 ns 归约。2 GiB 客体中各分配 1 GiB 给主机和 PIM。PIM 窗口从 PA 1 GiB 开始，映射到 VA 0x50000000，64 MiB 窗口实际使用 919,808 B。gem5 会提示器件额定容量与映射容量不同。实验使用的是映射容量。

**功能结果。** 三个请求各输出的 token ID 依次为 `[1653,193,496]`、`[133,72,163]`、`[1178,1590,637]`。检查点和合成数据各自的 18,432 个 logits、58,112 个 KV 标量与独立参考最大绝对误差均为 0。检查点的两组完整 gem5 记录和两组 SDE 记录散列相同，计时版的两个输出与去掉 KV 的参考相同。合成数据只测 SDE。

**时序结果。** 计划自动选择 2+2 隔离和暂存复制。串行对照沿用相同地址和通道，将每个就绪 Decode 步放在对应 Prefill 块之前执行。两种策略各执行 294,912 条 MatrixOP、2,590,208 次 PIM MAC。两个 PIM 通道分别承担 198 个 rank 任务、2,590,208 B 矩阵读取和 103,056 B 总线传输。四个通道均无刷新逾期。

| 计时版指标 | 固定 2+2 串行 | 固定 2+2 跨请求交错 |
|---|---:|---:|
| 三请求总时间，ms | 24.853488 | 24.988997 |
| KV 暂存复制与发布总时间，ms | 0.336780 | 0.336294 |
| 配对期间投影命令在途窗口累计，µs | 0 | 50.963 |
| 共同到达后的平均首 token 时间，ms | 14.596 | 14.652 |
| 六个相邻 token 间隔的均值，ms | 2.110 | 2.905 |

| 请求 | 串行首 token，ms | 交错首 token，ms | 串行两次生成间隔，ms | 交错两次生成间隔，ms |
|---|---:|---:|---:|---:|
| A | 6.225 | 6.223 | 0.745、4.914 | 4.914、2.352 |
| B | 14.096 | 14.130 | 0.696、4.916 | 4.908、3.874 |
| C | 23.465 | 23.603 | 0.686、0.702 | 0.688、0.698 |

交错总时间增加 0.135509 ms，约 0.55%。A、B 各自的第一次 Decode 要等到新请求的块推进至最后一层才能采样，C 在排空阶段不承担这类等待。驱动每块最多配一个 Decode 步，采样位置也与块结束绑定。这是改进调度粒度的直接动机。单次确定性微型用例不能支持长期吞吐、尾延迟或统计显著性结论。

## 结果边界与下一项实验

1. 计时仅使用 `timed_plan`、`timed_serial`。完整校验版的 KV 回读另耗约 3.77 ms。在途窗口从投影提交返回开始，到首次等待前或设备完成时刻中较早者为止，其中可能还有非矩阵主机指令。仅在两请求配对时累加。实际 MatrixOP 与 PIM 同周期忙碌的交集仍需逐周期跟踪。
2. CPU 的不可缓存窗口复制与设备广播、部分和回传分别计费。设备按 BF16 矩阵地址判断参与的通道和 rank，完成时间由分片、刷新、总线和 rank 模型给出。空闲状态确认时用功能内存接口读写实际数据，按固定 FP32 顺序归约。尚未逐 bank 执行内部读写，也未逐条模拟部分和归并或缓存一致性协议。
3. `est_serial_ns` 代表全通道串行。编译器用 B=1、S=70、一个 M=64 块和每层 4 条聚合命令作初始估计。当前数值运行每层发 23 条命令，有 6 个块、6 步 Decode、主机注意力和词表投影。这里的固定 2+2 串行对照用于隔离交错的影响，不能直接用这个 ROI 计算编译器预测误差。
4. 下一项实验应保留这组逐值校验，在同一物理布局下比较块级等待和按 Decode 就绪时间推进。先将 7 次投影与 16 次逐头命令、主机依赖、尾块、发布和轮询分别计入代价，再在未用于校准的长度和请求组合上比较全通道串行、固定分区和编译器选择。大形状的[时序与容量回归](../refresh/README.md)单独报告。

## 相关回归

```bash
python3 -B tests/cross_request/test_hal.py -v
python3 -B tests/cross_request/mapping.py
python3 -B tests/schedule/test_schedule.py -v
python3 -B tests/refresh/test_capacity.py -v
python3 -B tests/regression/test_trace_replay.py -v
# Exp2 的独立融合、非融合测试使用默认 build/ace-compiler。
bash scripts/build_ace_compiler.sh
ACE_TEST_SDE=1 python3 -B tests/regression/test_exp2_mode_c.py -v
```
