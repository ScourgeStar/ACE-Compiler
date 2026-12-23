# P6.1 跨请求推理与微架构基线

本阶段验证一条共享四通道 DDR5 上的推理路径。CPU 内的 ACE 执行 Prefill GEMM，专用 CPU 线程向 DIMM-PIM 提交 Decode GEMV 和注意力命令。编译器可独立选择注意力与 FFN 分片。默认保留单份 BF16 投影权重，选择性复制、分组和完整复制仍可作为对照。单个请求只有在全部 Prompt 层执行完成、KV 发布并产生首个 Token 后才能进入 Decode。

## 证据边界

| 数据 | 模型、工作量及验证范围 | 结果 |
|---|---|---|
| [真权重功能检查](p61_quality_qwen.json) | Qwen2.5-7B 原始四分片，28 层，SDE，注意力 TP4、FFN TP8、PIM 输出头 | 两条短请求，3 个生成 Token，423 条 PIM 命令 |
| [7B 两层同工作量对照](p61_pairs.json) | M64，9 核 Hybrid，零投影权重 O3，三个形状各测单独 Prefill、单独 Decode、串行和跨请求并行 | 与同形状串行相比，跨请求耗时分别下降 2.45%、5.81%、4.80% |
| [编译器网格选择](P61_DEPLOYMENT.md) | H128、F256、2 层，9 核 O3，非零合成权重 | 相同配对轮次中全层 2×4 为 329.817 µs，混合网格为 346.579 µs，编译器选中前者 |
| [切片选择](p61_cadence_evidence.json) | H128、F256、4 层，5 核 O3，非零合成权重，16 次全流重放 | 锁定 K2/B2，留出集串行 1,006,132 ns，跨请求 748,749 ns，串行耗时除以并行耗时为 1.344× |
| [多组 Decode](P61_MICRO.md) | 2 层 TP4，非零合成权重，5 个请求，3 种分组 × 2 种调度 | 整批合并使跨请求时间从 842.963 µs 降至 820.249 µs，PIM 内部矩阵读取减少 58.1% |
| [输出头与数值测试](P61_NUMERICS.md) | V=152064、D=3584，零权重 O3 计时，另用非零输入检查归约与并列最大值 | PIM B1 至 B4 的完整 ROI 依次为 3.383、4.295、6.441、8.586 ms |
| [CPU 与 PIM 输出头对照](p61_cpu_head.json) | 同一 B1 客体，CPU 1/4/8 核和单核协同 8 个 PIM rank，完整词表，含 Argmax | CPU 三档 ROI 为 128.714、37.798、25.041 ms。8 核耗时为 PIM 路径的 7.40 倍 |
| [服务层敏感性](P6_SERVICE.md) | 28 层解析投影，历史层成本加新测输出头，400 条记录各重复三个到达率 | 常规负载下串行、K4、动态 K2–4、动态 K2–7 分别达标 1129、1130、1130、1132 次 |

**使用范围。** SDE 只检查功能。gem5 数据反映给定时序模型，尚缺实物 DIMM-PIM 独立标定。两层、四层及单算子的计时不能直接代表 28 层真权重服务吞吐。两条短请求也无法评估模型质量的统计分布。现有结果足以运行跨请求调度和分片对照，尚不足以声称任一策略对所有负载最优。

## 7B 真实尺寸的两层对照

三组使用同一个 ELF 和相同的 9 核 O3 拓扑。8 个线程运行 M64 Prefill，注意力 2×4、FFN 1×8，另一个线程负责独立请求的一步 Decode。两层共享一份 BF16 投影权重，DDR 参数沿用下文默认设置。表中 S 为 Decode 追加当前 Token 之前的 KV 行数。每项取一次通过核验的完整 ROI，单位为 ms，不含词表投影及后续采样。

| Prefill 起点 | B | S | 单独 Prefill | 单独 Decode | 串行 | 跨请求并行 | 串行 / 并行 | 耗时下降 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 1 | 1280 | 37.870 | 3.181 | 41.056 | 40.052 | 1.025× | 2.45% |
| 448 | 2 | 1280 | 39.399 | 4.359 | 44.094 | 41.532 | 1.062× | 5.81% |
| 960 | 1 | 4032 | 52.223 | 5.121 | 56.633 | 53.914 | 1.050× | 4.80% |

对照使用同一驱动直接测得的串行时间。单独运行时的缓存和调度状态会改变，把单独 Prefill 和 Decode 相加会给出不同的分母。三组的串行和并行均执行 58,261,504 条 ACE 矩阵指令。按表中顺序，每组两臂的 PIM 命令数分别为 30、46、30，MAC 数分别为 484,456,448、968,912,896、523,909,120。每个 Decode 请求在两层合计发布 4096 字节 KV。12 次有效运行均无刷新违约，最长不可抢占量子为 786.593 ns。首轮另有六次失败，见[故障记录与复查](P61_NUMERICS.md)。

虽然三组并行时的 PIM 活动区间均完全落在 Prefill 窗口内，但两阶段各自都变慢。以 B2 为例，客体计时中 Prefill 从串行的 39.734 ms 增至 41.530 ms，Decode 从 4.354 ms 增至 4.871 ms。主机读写因 PIM 忙而未就绪的检查从 560 次增至 1,834,770 次，允许同一事务多次计数。并行最终节省 2.562 ms。并行覆盖率无法直接给出净节省，也不能保证单个 Decode 更快。

### 服务模型能否外推

[逐项复核](p61_transfer.json)使用旧模型的层成本预测相同的两层工作，保留旧系数，不用新数据回拟。预测的单独 Decode 时间分别低于新观测 12.82%、19.63%、31.44%。长上下文组的并行总时间预测偏低 7.29%。差异可能同时包含运行时版本、旧探针的核数和位置外推误差。

在替换输出头成本后的 K4 重放中，同时匹配填充后 M、Prefill 起点、B 和平均输入 KV 长度的切片，常规负载为 0/21,636，压力负载为 1/36,480。匹配时尚未区分每个请求的 KV 长度和切片深度。三组测量适合检查指定形状下的并行代价，无法据以修正全工作负载吞吐。下一步应从独立训练轨迹按这些维度联合采样，优先覆盖 B1/B2 的长 KV，并对固定 K4 与动态 K2–4 使用相同的服务窗口验证 TPOT 和达标请求数。

## 调度与容量

- `--hybrid` 把注意力 2×4、FFN 1×8 加入候选。使用 `--measured-only` 时需要与目标模型、启用的分片和运行条件匹配的配对数据。7B 默认解析成本只辅助排序。缩宽模型已有反例，不能把 7B 的分片选择写死在编译器里。
- `--pim-lm-head` 当前适用于 `shared`、快速运行时、词表大小为 32 的整数倍。加载时按 32 行转换输出矩阵，绑定词嵌入的模型直接从同一面板查表。每个完成的 Prompt 使用一次 B1 命令，每个 Decode 快照合并一次输出头命令。CPU 仍负责归一化、Argmax 和采样提交。7B 输出头移动 1,089,994,752 字节，同时为环形队列预留足够的输出空间。
- `--decode-batch` 是一次从就绪队列选取的请求上限。`build --decode-micro-batch N` 可将同一快照按宽度 N 切分，要求 `shared` 快速路径和 `--decode-thread`。宽度 0 为默认整批。每组独立遍历分配给 Decode 的层范围，保留私有 KV 和激活。所有组在本轮末合并采样，下一轮才能消费新 Token。本实现没有在窗口内回填新到达的请求。微批宽度为显式编译参数，校准部署沿用其冻结的合批方式。
- 7B 的 28 层投影权重为 13,050,576,896 字节。按 4096 行上下文、四路 Decode、8 个 Prefill 线程、TP4/TP8 和当前内存估算，单份权重在 24/32 GiB 下可预留 42/79 个槽。24 GiB 是容量分析点。内存预算同时考虑 CPU 前缀、归约暂存、KV、输出头、嵌入和保守余量。
- 固定 K 与动态 K 共享服务层队列及首个、后续 Token 的采样成本。动态 K 仅用于定时重放。新测输出头替换插值后，动态 K2–7 的最差 P99 TPOT 为 227.4 ms，固定 K4 和动态 K2–4 均约为 137.3 ms。优先沿用 K4 与 K2–4 做尾延迟对照。新调参需要另划未使用的评估集。

## 数值与测量完整性

[7B 复核脚本](p61_quality_qwen.py) 先验证模型导出、固定的 Transformers 参考和原始分片索引。独立 NumPy 路径直接读取 Hugging Face 权重，逐层展开，按注意力 TP4 和 FFN TP8 的归约顺序计算。两个请求的 456,192 个 logits 与 372,736 个有效 KV 元素均未观察到绝对误差。三个贪心 Token 都与 [Transformers 参考](../../tests/framework/qwen7b_reference.json) 一致。CPU 向量化输出头和 PIM 的 FP32 求和顺序不同，独立的绑定嵌入测试要求全部 Token 和 KV 完全一致，并逐元素检查 logits 的绝对误差。

实验机曾出现 SDE 异常和大文件读取校验不一致。一次不一致在仅释放对应实验文件的页缓存并重读后消失，另一个哈希不匹配的副本被排除。归档对应单独重跑，运行前后导出权重 SHA-256 均为 `36ec41ac…`，原始分片全部通过校验。两次完整输出文件的 SHA-256 均为 `6e87777a…`。目前无法确定异常根因。复验时应独立检查运行前后的权重和完整捕获文件。

[训练集](p61_train.json)和[留出集](p61_test.json)各使用三条不同的请求，共用同一 ELF 和相同权重。每组运行 K∈{2,4}、B∈{1,2} 的串行、并行对照。先用训练集选择满足全部请求 SLO 的最短耗时方案并[锁定选择](p61_locked.json)，然后执行留出集。留出 K2/B2 两臂均执行 61,440 条矩阵指令、5,327,872 次 PIM MAC 和 396 条命令，刷新违约为 0。数据来自客体重放时钟，包含首尾处理的 ROI 另存。归档保留采集时的开发中源码指纹和 dirty 标记，当前编译器另行重建客体并对照留出耗时。

## DDR 控制器对照

模拟四个 32 位 DDR5-4400 通道，每通道两 rank，每 rank 32 个 bank、8 个 bank group。PIM 以 rank 为粒度，按 BF16 输入、FP32 累加，内部带宽倍率 4、每 rank 128 GFLOP/s，命令启动 150 ns，默认对照为单行缓冲，量子除数 8。双行缓冲作为理想硬件敏感性情景，尚未计入额外面积与能耗。

SE 客体路径会改变进程初始栈布局和 ROI 入口时的缓存状态。原先一轮 200 ns 加 rank 交错的阻塞计数从 1,742 增至 2,150，两个输出目录的路径长度不同。现在通过 `--stable-argv` 固定客体文件路径长度及相对输入参数，并核验四个通道的实际仲裁设置。下表为[固定参数的六组实测](p61_controller.json)，每组都通过 SDE、NumPy 和 O3 输出检查。

| 主机读窗口 | Rank 交错 | ROI (µs) | 阻塞检查次数 | 行冲突 |
|---|---|---:|---:|---:|
| 0 ns | 关 | 1734.560 | 2731 | 205 |
| 200 ns | 关、开分别执行 | 1734.560 | 2731 | 205 |
| 600 ns | 关 | 1734.393 | 2810 | 205 |
| 1200 ns | 关、开分别执行 | 1734.402 | 2289 | 222 |

本负载下 rank 交错实际推迟次数为 0，六组均无刷新违约。1200 ns 的阻塞计数下降，行冲突增加，ROI 变化不足 0.01%。保留原来的默认值。阻塞计数、PIM 活动时间与 Prefill 窗口交集均不能单独证明吞吐提升。

## 验收结果

2026 年 12 月 23 日在实验机完成验收。按 `tests/framework` 中发现的测试全名去重，271 项全部通过。

| 范围 | 通过情况 |
|---|---|
| [统一验收](../../scripts/check_p6.sh) 的 P5 及兼容性测试 | 91/91，含冻结部署的正向重建 |
| P6 与 P6.1 | 61/61，含拒绝旧 ELF、重建两层与输出头客体、数值与设备计数核对 |
| 其余框架测试 | 119/119，含单独补跑的原始 Llama 检查点、两项 7B 尺寸 SDE 和九核 O3 |

另行通过 C 队列检查、14 项 HAL、调度、刷新与校准测试，以及 34 项 PIM 窗口和详细计数检查。[模拟器源码核验](../../scripts/check_gem5_sources.py)从 `9d368896ce11` 和 18 个补丁重建了 51 个文件，均与实验机对应文件一致。该检查只验证源码一致性，不能证明模拟器已用独立硬件数据校准。

## 复现

从仓库根目录运行。完整验证需要实验机的 ACE 工具链、SDE、gem5 源树、当前二进制及冻结的 P5 模拟器。P5 正向用例从 Git 提交 `5e84b8e09507ae2b55885a74ee5a0e917ffaafa6` 在临时目录重建，默认使用同目录 `gem5.fast.p5`，可通过 `ACE_P5_GEM5` 指定位置，仍严格验证摘要。P6 重建旧部署时必须拒绝不同的客体 ELF。

不带 `--o3` 的 `bash scripts/check_p6.sh` 可重算解析结果、核对归档并运行本机支持的测试。带 `--o3` 的命令还会比对补丁与模拟器源码，编译并运行小型客体。两种模式都不会重新生成完整词表、7B 两层长时仿真或下载检查点。独立采集这些数据时使用[输出头和四臂对照的命令](P61_NUMERICS.md)。复现时应将耗时与使用相同工具链和输入配置的记录进行比较。新运行的 Git 版本、工作树状态和实验编号会改变来源清单的摘要。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=experiments/placement
bash scripts/check_p6.sh --o3
work=$(mktemp -d "$PWD/build/p61-repro.XXXXXXXX")
python3 -B "$p/p61_cadence.py" --measure "$work/cadence" --jobs 2
python3 -B "$p/p61_cadence_audit.py" --raw "$work"/cadence/experiment-* \
  --archive "$work"/cadence/experiment-* --out "$work/receipts.json"
python3 -B "$p/p61_controller.py" --measure "$work/controls" --out "$work/controls.json"
python3 -B "$p/p61_micro.py" --out "$work/grouping" --jobs 2
```

扩展回归需要额外的 Llama 检查点目录 `LLAMA_DIR`。下列命令覆盖统一验收之外的框架测试。

```bash
export PYTHONPATH="$PWD/tests/framework:$PYTHONPATH"
export ACE_TEST_FRAMEWORK=1 ACE_TEST_CADENCE_GEM5=1 ACE_TEST_TENSOR_GEM5=1
export ACE_TEST_TENSOR_7B=1 ACE_TEST_LLAMA_MODEL="${LLAMA_DIR:?set LLAMA_DIR first}"
python3 -B -m unittest -v test_attention_exact test_cpu_only test_framework test_graph \
  test_layer_skew test_mapped_weights test_oracle test_p0_fixes test_p2_adaptive \
  test_p3_multicore test_p4_analytical test_p4_cadence test_p4_perf_opt test_pipeline \
  test_placement test_placement_integration test_replay test_requests test_service \
  test_tensor_kernels test_tensor_prefill test_tp_matrix test_weights
```

真权重验证使用本地模型目录，设置 `QWEN_DIR` 指向与[固定参考](../../tests/framework/qwen7b_reference.json)相同的原始版本。完整捕获与原始权重只保留在本地。

```bash
python3 -B -m ace_compiler build --model "$QWEN_DIR" --out "$work/7b" \
  --placement shared --fast-runtime --tail-tiles --tensor-parallel 4 \
  --ffn-tensor-parallel 8 --pim-lm-head
sha256sum "$work/7b/weights.bin"
python3 -B "$p/p61_quality_qwen.py" --capture --bundle "$work/7b" \
  --case "$work/capture" --checkpoint "$QWEN_DIR" --out "$work/quality.json"
sha256sum "$work/7b/weights.bin"
```
