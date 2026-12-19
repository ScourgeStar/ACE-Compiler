# ACE 与 DIMM-PIM 微架构校验及性能基线

[汇总数据](RESULTS.md)给出本阶段的读带宽、单次投影、PIM GEMV 和端到端请求时延。**在两层合成 Qwen2 的四请求实验中，允许跨请求配对的四组配置均未测到净加速。** 相同调度下，交错执行比串行多耗时 0.14% 至 0.42%。这个结果仅适用于表中固定参数和输入。

## 复现

在 `13950hx` 的 `~/workspace/ACE-Compiler` 下运行。使用与[推理框架](../../docs/FRAMEWORK_GUIDE.md)相同的 LLVM、MLIR、SDE、GCC、NumPy 和带 [0001–0014 补丁](../../third_party/gem5-patches/README.md)的相邻 gem5。行业对照还依赖实验机上的 LIBXSMM 2.0.0 和 oneDNN 3.14 静态库。每次新建输出路径。

```bash
cd ~/workspace/ACE-Compiler
job="$(mktemp -d "$PWD/build/calibration.XXXXXXXX")"
taskset -c 16-31 bash scripts/check_calibration.sh "$job/run"
```

[统一脚本](../../scripts/check_calibration.sh)重建编译器，然后并行跑部件与服务实验。有一项失败就停止汇总。诊断信息在 `build.log`、`components.log`、`serving.log` 和各用例的 `run.log`。实验机 CPU 16–31 的绑核仅限制模拟器及 SDE 所在的主机范围。gem5 客体始终是 1 个 2 GHz O3 核。oneDNN 采用单线程，宿主 CPU 绑定会影响它的动态指令计数，详见[分核对照](onednn/README.md)。

可单独复核原始记录。只看仓库中随附的结果时，最后两条命令无需实验机或编译工具链。

```bash
source scripts/framework_env.sh
raw="$PWD/build/calibrate.HCvo1HnS/suite"
python3 -B experiments/calibration/projection.py --audit --out "$raw/projection"
python3 -B experiments/calibration/serving.py --audit --out "$raw/serving"
python3 -B experiments/calibration/summary.py
python3 -B experiments/calibration/test_calibration.py
```

## 校验对象

| 层级 | 方法与检查 | 证据 |
|---|---|---|
| ACE 执行单元 | 1、2、4、8 条依赖链，3 个循环长度，分别扰动延迟、发射间隔和单元数。用相邻差分消去固定开销 | [探针说明](ace/README.md) · [12 组 SDE 与 33 组 O3](ace/report.json) |
| 主机读路径 | 同一核的 L1、L2、4 MiB 指针追逐和顺序读，DDR4、DDR5 各用两个主机通道 | [读路径说明](ddr/README.md) · [8 组 O3](ddr/result.json) |
| Prefill 线性投影 | 当前 MLIR 编译器生成的 K 投影和 LIBXSMM ACE1 AOT 内核。所有 32,768 个元素核对 NumPy 及 oneDNN 整数参考 | [驱动](projection.c) · [脚本](projection.py) · [6 组 O3](projection/result.json) · [oneDNN](onednn/result.json) |
| PIM 命令 | 带地址单 GEMV，改变跨 rank 分布、内部带宽、算力和归约参数。独立计算各 rank 行数、总线字节和归约时间 | [模型与方法](pim/README.md) · [11 组 O3](pim/result.json) |
| 端到端 | 五组场景，各跑串行和交错。完整数值校验与计时分开，逐轮重演 FIFO、轮转、所有权和图依赖 | [脚本](serving.py) · [10 组 O3](serving/baseline.json) |

## 校准范围与计时口径

- 本轮校验模拟器对输入参数的响应和内部计数一致性。13950HX 没有可用于原生计时的 ACE 或 DIMM-PIM。缺少独立硬件观测，默认参数仍是待检验的假设。SDE 用于功能与指令检查，不能据此推算目标机器时延。
- 默认 ACE MatrixOP 延迟 8 周期，发射间隔 2 周期，1 个可流水单元。每条 TOP2BF16PS 执行 512 个 MAC。以一次 MAC 计两次运算，2 GHz 下寄存器循环上限 1.024 TFLOP/s。四条独立链已达到每条 2 周期。实际矩阵投影还包括访存、打包、回调和写出。
- [计数器读取](roi.py)采用首段完整 ROI 的 `simTicks`、`simFreq` 和 `numCycles`。时基 1 ps，周期 500 ticks。分开记录控制器入口字节、DRAM 实际读写字节和 PIM 的内部矩阵访问、DQ 传输。实际 DRAM 字节与突发数乘每次突发字节交叉核对。旧脚本 `dram_read_bytes_total` 来源是 `bytesRead::total`，不能直接用于计算引脚带宽。多 rank 的 busy 或 wait 累计值不能直接加到墙钟时间中。
- 投影独立使用 DDR4-2400 双 64 bit 或 DDR5-4400 双 32 bit 通道。服务使用 DDR5-4400 四通道 2+2 隔离、每通道双 rank，每 rank 32 个 bank、8 个 bank group，关闭预取。PIM 采用 4 倍内部带宽、128 GFLOP/s/rank、150 ns 启动、16 路归约、每级 1 ns、额外 KV 确认延迟 20 ns。运算为 BF16 输入和 FP32 累加，每次至多一条逻辑 PIM 命令在途。各通道的最长不可抢占时间、CA/DQ、等待及刷新违例见 JSON。
- PIM 7B 形状使用合成输入，大矩阵只写入 8 个非零候选行，按照整个稠密矩阵计时并访问全部元素。Gate 和 Down 同为 135,790,592 B，设备提交返回至就绪只相差约 0.595 µs，就绪至轮询回读完成相差约 526.473 µs。该差异提示应分开建模返回向量和主机复制。尚未隔离轮询与拷贝各自的贡献。

## 投影对照限制

统一计算 64 × 3584 乘 3584 × 512，使用 Qwen2.5-7B 的 K 投影形状，关闭偏置。输入为可精确表示的合成 BF16，输出为行主序 FP32。两种后端均在计时前准备权重和分配缓冲区，以 2 MiB 缓冲区逐缓存行访问后开始测量。每次仅一个 GEMM，计时包含输出存储。所有计时用例都必须提交 229,376 条 MatrixOP，并与 SDE、独立参考的输出逐位一致。

- `mlir` 由生产编译管道生成，含当前激活处理及计划回调。
- `pack` 使用 LIBXSMM 导出的 64 × 32 微内核和本实验的外部 C 打包循环，输入重排在 ROI 内。该实现的耗时包含外部循环开销，不能代表 LIBXSMM 的最佳性能。
- `prep` 使用同一微内核，提前准备激活，提供不含输入转换的参考。两次测量的缓存状态可能不同，直接相减无法得到严格隔离的打包耗时。
- `xsmm` 为 LIBXSMM 直接读取稠密激活的路径。当前 gem5 对这条路径在 DDR4 和 DDR5 下均报告非法指令。其 SDE 数值校验保留，不计入时间表。oneDNN 同样仅报告 SDE。这里没有基于库最优性能的加速比结论。

## 跨请求对照及结果解释

[四请求输入](../../examples/framework/batch.json)固定在 0 ns 同时到达，生成上限依次为 4、3、2、1。模型为[两层合成 Qwen2](../../models/qwen-tiny-cross.json)，不启用 EOS 或取消。每个策略对使用同一客体、请求、KV 容量、槽位和 Decode 批次。以 `run --engine sde --verify` 先检查完整 logits、有效 KV 与两种顺序。随后以 `replay --engine gem5 --pim-detail` 计时，排除权重初始化、完整张量回读和文件输出，保留门铃、图检查、队列及时间戳记录。

| 场景 | 槽数 | 每轮 Decode 上限 | 选择原因 |
|---|---:|---:|---|
| one_slot | 1 | 1 | 没有可配对请求的负对照 |
| one_lane | 3 | 1 | 单路 Decode 与异请求 Prefill |
| two_lanes | 3 | 2 | 两路 Decode 同轮轮转 |
| prompt64 | 3 | 2 | 第二个提示替换为 64 行 |
| prompt65 | 3 | 2 | 第二个提示在上述前缀上追加一行，触发额外 64 行计算块 |

所有比例以同一行的串行时间为分母。五组都是四请求的有限观察窗口，不能用来估计线上尾延迟。单槽下两种执行模式差异为 0.0515 µs。三槽双路中，交错时实测在途窗口 24.4493 µs，整体却慢 13.7325 µs。两种策略都执行 147,456 条 MatrixOP、180 条逻辑 PIM 命令和 1,781,248 次 PIM MAC。交错模式少提交 64,894 条总指令，DRAM 的读写量分别增加 44,672 B 和 40,320 B。不能把在途窗口直接视为节省时间，也不能单凭这些总量判定因果。

第二个提示从 64 行增至 65 行时，MatrixOP 从 147,456 增至 184,320，交错时间增加 976.6055 µs。输入长度还会改变注意力、KV 容量和地址，边界对照包含这些变化。下一项诊断应固定操作数与槽位，分别计量激活打包、主机注意力、提交、等待和回读，再比较不同规模的真实投影。暂不据此调优参数。

## 复现与失败记录

初次并行试跑出现过 O3 重命名阶段异常、长时间未完成以及一次客体非法地址异常。原输入的独立复跑正常，根因尚未确定。失败日志保留在实验机 `build/calibrate.HCvo1HnS/{serving,r2}`，未并入基线。另发现 x86 SE 的参数字符串会占用客体栈，目录长度变化会干扰对照。两个 SE 入口增加可选的 `--guest-cwd`，让基准使用相同的客体程序名和相对路径，并检查每组对照的 ROI 起点。默认推理接口保持原有行为。

实验机 `build/calibrate.HCvo1HnS/r3` 和 `independent` 两个独立构建的服务汇总逐字节相同。增加逐轮时间字段后，用同一收集器重读两批原始记录，再与 `build/calibrate.HCvo1HnS/suite/serving` 的第三批汇总逐字节比较，三批一致。投影独立构建两次也得到相同结果。重复执行验证了确定性，不能当作独立硬件样本计算置信区间。完整的统一脚本结果位于 `build/calibrate.HCvo1HnS/suite`。代码仓库只保留汇总和复现入口。
