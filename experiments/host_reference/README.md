# W3b 同平台纯主机参照

这条对照回答一个问题。在相同 ACE 机器上完成同一组已经就绪的推理工作，相比使用既有 ACE 库的主机方案，完整的 ACE + PIM 系统能节省多少时间？

本目录以 [P93 的封版提交](https://github.com/ScourgeStar/ACE-Compiler/commit/9aea0b5b22da9b4b1ce4dd3437271d5a12241f72) 为基础。只新增纯主机一条计时，复用 [冻结的 W3b](../p93/frozen/freeze.json) 的 06、07、08 三条原始记录。W3b 在补测前已经是项目汇报的执行时序示例。这条事后匹配的参照只支持对该窗口的判断。

## 重建方法

- 选用早于本仓库首个提交的 [LIBXSMM ACE1 版本](https://github.com/libxsmm/libxsmm/commit/31a5bfaa335a7a9156077c425d7455048a021887)。64 列、32 行、K=3584、输出跨度 512 的投影内核与[项目早期标定](../calibration/projection/result.json)的库二进制逐字节一致。整段推理驱动为此次重建，共用项目的 AVX10 非投影算子与 KV 存储约定。没有历史整网系统的计时记录，也没有搜索最优主机实现。
- 主机用一个协调线程和八个计算线程。先把 B、C 两条独立 Decode 请求合批，再处理 A 的 Prefill。Q、K、V、O、Gate、Up、Down 全部调用上游库的 ACE1 投影，输出按列均分，QKV 共用一次输入打包，Gate/Up 也共用一次。权重在计时前准备，激活打包、注意力、归一化、残差与线程同步计入计时。
- 库的两行特化在 SDE 数值正确，但在冻结的 gem5 版本上发生无效指令异常。计时沿用该模拟器，在 BF16 投影中用 16 个物理行承载 2 个有效行，其余 14 行填零。只有两个有效行进入后处理、注意力与 KV 缓存。该实现的填充与存储开销计入基线。没有把补零行算作额外请求。
- 主机只有一份预打包投影权重，使用库自身的 64 列布局，位置与当前系统相同。当前系统的 ACE 及 DIMM-PIM 共享一份 Panel32 权重。两边均保留相同的四通道硬件与 PIM 设备。主机只读时钟，不提交 PIM 任务。

## 相同工作与计时边界

| 项目 | 固定条件 |
| --- | --- |
| 机器 | gem5 X86 O3，9 核 2 GHz，每核 512 KiB 私有 L2，32 GiB 共享 DDR5，4 通道，每通道 2 rank，每 rank 8 组、32 bank |
| 模型 | Qwen2.5-7B 主体尺寸，D=3584，FFN=18944，28 个 Q 头、4 个 KV 头，每头 128。BF16 投影，FP32 累加 |
| 请求 A | 位置从 128 开始的 32 行 Prefill，执行第 24 至 27 层（层编号从 0 起） |
| 请求 B、C | 独立历史 KV 长度分别为 1024、1536。各追加 1 个位置，每条请求执行全部 28 层的一步 Decode |
| 输入 | 与 P93 的 zero-timing 设置对齐。投影权重、偏置和历史 KV 为零，RMS 权重为一。每行首元素 A=0.25，B=0.25，C=0.50，其余为零 |
| 延迟 | 以 WORKBEGIN 到 WORKEND 为全部完成时间。Decode 时间为窗口启动后直到两条 Decode 均完成。检验 52.5 ms 时限。排除初始化、词嵌入、输出头及采样 |
| PIM | 秩级，量化除数 8。每层 7 条批量投影和 16 条分组 QK/PV 指令，共 644 条。56 次 KV 发布，可见字节 114688。主机参照均为 0 |

`verify.py` 用首个完整的 ROI 统计块核对两端计数，逐一检查冻结的原始文件摘要。只从配置比较中排除客户程序段中的命令、目录、可执行文件及输出路径，另行比较推理参数。主机每个计算线程应提交 32,772,096 条 MatrixOP。P93 把 Decode 移到 PIM，CPU 的 Prefill 共提交 58,261,504 条 MatrixOP，PIM 执行 13,564,780,544 次乘加。两条路径的物理指令数会随实现变化。

主机到联合方案的加速比等于主机全部完成时间除以联合方案全部完成时间。缩时比例等于两者之差除以主机时间。这个对照同时改变内核、布局、PIM 使用方式和调度。判断项目内的调度收益时，单独用 06（分步策略在此选串行）或 07（固定八核门控）与 08（联合方案）配对。每个百分比都保留自己的分母。

## 复核现有结果

```sh
hr=experiments/host_reference
python3 -B "$hr/verify.py" "$P93_EVAL/runs" --host "$SCRATCH/xsmm16/w3b"
python3 -B "$hr/check_links.py" "$SCRATCH/xsmm16"
```

第一条只需要四个目录中的 launch.json、config.ini、guest.bin、stats.txt 和 summary.json，以及 P93 的冻结与结果文件。第二条读取运行目录中的二进制、源文件和导出内核，逐字节验证 SDE 和 O3 四份可执行文件内的投影。主机的非零 SDE 检查用精确可表示的输入核对 905,216 个输出。零权重的 SDE 驱动另行检查一层 Decode 和一层 Prefill。小型 gem5 指令检查和 SDE 均不提供性能数字。

## 重新计时

在匹配 P93 的 Linux 计算节点上使用原有 `scripts/framework_env.sh`、冻结的 gem5 二进制、T02 目录和 P93 原始 runs 目录。按集群规则在计算节点运行。新目录须尚未存在。LIBXSMM [源码归档](https://codeload.github.com/libxsmm/libxsmm/tar.gz/31a5bfaa335a7a9156077c425d7455048a021887) 由调用者提供，脚本校验归档摘要，原始文件保持不变。

```sh
bash experiments/host_reference/replay.sh "$NEW_SCRATCH" "$LIBXSMM_TAR_GZ" "$P93_EVAL/runs"
```

`replay.sh` 按照原计时的顺序生成投影、验证 SDE 与模拟器兼容性、构建主机驱动、做功能检查并运行这一个 O3 窗口，最终生成 `comparison.json` 和 `links.json`。
