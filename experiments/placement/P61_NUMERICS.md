# P6.1 数值与计时驱动验收

本页记录 2026 年 12 月 23 日的内核回归、完整词表输出头计时和两层 O3 故障复查。各项测量的边界和对服务模型的影响见[验证报告](P61_VALIDATION.md)。

## SDE 功能检查

在仓库根目录执行以下命令。四项测试已全部运行通过。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ACE_TEST_P6_DRIVERS=1 PYTHONPATH="tests/framework:$PYTHONPATH"
python3 -B -m unittest -v test_p6_numerics
```

| 检查 | 覆盖与结果 |
|---|---|
| Decode Softmax | 78 组输入的全部 BF16 概率与独立标量实现逐项相同。覆盖向量尾部、亚正规数和 1 至 32,768 的多种序列长度 |
| 输出头 | 256 词表、隐藏维度 64、B4。CPU 1/4/8 线程与功能 PIM 在末片胜出时均得到 `[255,254,253,252]`，跨分片并列时均得到 `[63,62,61,60]` |
| 多批 Decode | 两层 H128、B2、4 个独立批次。Shared、G-half 和选择性复制各跑 Serial、Cross，六次均为 8 个独立请求、184 条命令。三种布局均拒绝容量不足的 4 MiB 窗口 |
| 实验矩阵 | 三个形状各含 Prefill、Decode、Serial、Cross 四个匹配的测量点。每组的可执行文件、线程拓扑、切片和控制器参数相同 |

### Softmax 边界

在长度 2,048、`scale=1/sqrtf(128)` 的输入中，首项为 0，中间 2,046 项均为 `-29.622272491455078f`，末项为 `-0.010408611968159676f`。旧实现的指数近似误差在分母中累积，末项由标量的 `0x3bd8` 变为 `0x3bd9`。仅对接近 BF16 舍入中点的最终概率做修正会漏掉这类误差。

[新实现](../../runtime/ace_nn_ops_avx10.c) 保留向量缩放、峰值归约和归一化。指数函数逐项调用 `expf`，FP32 顺序求和。遇到可能被 `VCVTNEPS2BF16` 冲零的极小概率时，按标量整数规则舍入。该反例复验得到 `0x3bd8`。本次结论限定于[测试覆盖的输入](../../tests/framework/p6_softmax_reference.c)和工具链。

普通的 `ace_fp32_to_bf16_avx10` 在整向量路径使用 `VCVTNEPS2BF16`，对 FP32 亚正规数会冲零，标量尾部则执行整数舍入。文件中 Decode 辅助函数的零误差注释只能按已验输入理解。上述 Softmax 的极小值保护只覆盖自身的概率转换。

### 输出头

[独立驱动](qwen7b_lmhead_driver.c)对每个分片的局部赢家按相同顺序重算一次点积，随后按词表顺序选择全局最大值，严格大于才更新。并列时保留最小 Token ID。额外点积和归约均计入 ROI。每个批次元素单独核验 Token ID，防止异或校验掩盖多处错误。嵌入表采用独立行主序，PIM 输出头采用 panel32。

### 完整词表 PIM 输出头 O3 实测

Qwen2.5-7B 的输出投影为 152,064 × 3,584，采用 BF16 零权重计时。每个批量实测一次。一个 O3 核负责嵌入行读取、最终 RMSNorm 和扫描全部 FP32 logits 选择最大值。四通道 DDR5-PIM 以一条命令完成批量投影。表中投影时间含提交与等待，ROI 还包含各阶段以外的计时开销。

| 批量 | 嵌入 μs | RMSNorm μs | PIM 投影 ms | CPU Argmax ms | ROI ms | Argmax 占 ROI |
|---:|---:|---:|---:|---:|---:|---:|
| B1 | 1.183 | 10.966 | 2.641960 | 0.729192 | 3.3833585 | 21.55% |
| B2 | 2.877 | 20.277 | 2.814074 | 1.457992 | 4.2952780 | 33.94% |
| B3 | 4.465 | 29.779 | 4.219792 | 2.186711 | 6.4408040 | 33.95% |
| B4 | 6.037 | 38.984 | 5.625169 | 2.915771 | 8.5860185 | 33.96% |

每批在 PIM 内部扫描一次 1,039.5 MiB 权重，实测 MAC 总数为 `544,997,376 × B`。每次各通道都完成两个 rank 任务，16 个通道观测的刷新违约总计为 0。B2 至 B4 期间 CPU Argmax 占 ROI 约三分之一，评估批量投影收益时须计入这段成本。每个样本的赢家均为 0。非零与并列输入的功能覆盖见上方 SDE 小词表测试。

[原始四行计时和核验数据](p61_head.json)由[只读审计程序](p61_head.py)从收据、首个 ROI 统计、配置和客体输出重建。审计逐项检查客体参数、四阶段之和、逐样本 Token ID、矩阵扫描、MAC、归约与 DDR 传输量。重建计时表与实验脚本输出的 SHA-256 均为 `675c7671627458ba49ad7e33fa354d5856580426f7f1d5b9267d1351230fc49f`。

仓库内可直接重放计时表核验和反例测试。第三条命令在保留原始数据的实验机上复核收据。三条命令均不会发起仿真。

```bash
python3 -B experiments/placement/p61_head.py
python3 -B tests/framework/test_p61_head.py
python3 -B experiments/placement/p61_head.py \
  --raw build/p61-head/experiment-9a08f7d5b12026e94f4cf25e
```

### B1 完整词表 CPU 与 PIM 对照

[四臂原始计数与计时](p61_cpu_head.json)使用同一可执行文件、相同的 B1 嵌入和 RMSNorm、4 GiB 模拟内存及四通道 DDR5。每个 O3 核频率为 2 GHz，配备 32 KiB 指令与数据一级缓存各一份、512 KiB 私有二级缓存。每个配置采集一次。CPU 路径在 AVX-512F 行主序点积中同步选择赢家，多核时额外重算每个分片的赢家并做全局归约，全部计入投影。其 `argmax_ms=0` 表示没有单独计时的扫描。PIM 路径由一个 CPU 核协调八个 rank，投影使用 panel32，计入 CPU 扫描的 0.729192 ms。

| 配置 | ROI (ms) | 主机读 (MiB) | 主机读带宽 (GB/s) | ROI / PIM ROI |
|---|---:|---:|---:|---:|
| CPU 1 核 | 128.7143790 | 1039.509 | 8.468 | 38.043× |
| CPU 4 核 | 37.7976915 | 1039.599 | 28.840 | 11.172× |
| CPU 8 核 | 25.0414985 | 1039.678 | 43.535 | 7.401× |
| CPU 1 核 + PIM | 3.3833585 | 0.597 | 0.185 | 1.000× |

主机读带宽按整个 ROI 计算。PIM 仍在 rank 内扫描 1,039.5 MiB 权重。两类配置的计算资源和权重布局不同。这个对照只量化给定模型参数下的单批输出头耗时，不支持等面积、等功耗或完整 7B 推理的加速结论。四次计时均无刷新违约。`python3 -B experiments/placement/p61_cpu_head.py` 可核对各臂的工作量、流量与比值。

如需独立复现，在同一个新目录依次运行两组测量，保持工作树和构建工具不变。两次命令共享同一份来源清单，生成的 PIM 表用于审计新 CPU 对照。

```bash
p=experiments/placement
work=$(mktemp -d "$PWD/build/head.XXXXXXXX")
for pattern in 'lmhead_pim_4ch_b[1-4]' 'lmhead_cpu_[148]c_b1'; do
  python3 -B "$p/bench_p6_lmhead.py" --out "$work" --matched-batches --only "$pattern" --jobs 2
done
python3 -B "$p/p61_head.py" --raw "$work"/experiment-* --out "$work/head.json"
python3 -B "$p/p61_cpu_head.py" --raw "$work"/experiment-* \
  --pim-reference "$work/head.json" --out "$work/comparison.json"
```

### 多批请求的含义

[两层驱动](qwen7b_tp_driver.c) 中的 `B × dec_batches` 表示同样多的独立请求。每个请求在相同的初始 KV 长度下前进一个位置，独占一个请求编号、各层 KV 和两份交替使用的隐藏状态。带偏移的调度可以先计算多个请求的前段层，再按同一请求编号恢复后段层。不同批次可复用算子临时区。计时结束后检查各请求的残差标记、各层 KV 所有者及新增行数。

该驱动使用零投影权重，测量一个 Prefill 块及若干独立的一步 Decode。它不执行跨 Token 的采样和重新嵌入。历史 P6 中重复使用同一批所有者的 `db4` 数据不能与当前独立请求的 `db4` 合并。

## 两层 O3 首轮故障与针对性复查

以下命令生成 12 个形状对照项。每项均为同一个 Hybrid-8P 客体程序，使用 8 个 Prefill 线程、1 个 Decode 线程、私有 L2、4 通道 DDR5、单行缓冲和量子除数 8。主机并发作业数与模拟核数相互独立。

```bash
p=experiments/placement
work=$(mktemp -d "$PWD/build/pairs.XXXXXXXX")
python3 -B "$p/bench_p6_7b.py" --out "$work" --suite p61_small_batch --jobs 2 --fresh
python3 -B "$p/p61_pairs.py" --out "$work/pairs.json" "$work"/experiment-*
python3 -B "$p/p61_transfer.py" --timings "$work/pairs.json" --out "$work/transfer.json"
```

首轮运行使用 12 个并发作业。下表只记录发现故障时的初次运行，以及为定位故障单独执行的复查。截断运行的 tick 上限仅用于判断能否越过初次故障点，不产生有效性能记录。

| Prefill 起始位置 / B / KV | 模式 | 首次故障 | 截断复查上限 | 独立完整复查 |
|---|---|---|---:|---|
| 448 / 2 / 1280 | Decode | `commit.cc` 报 FloatMemWrite 无可用 FU，tick 1,915,259,500 | 2,200,000,000 | 通过，4.358517 ms，46 条命令 |
| 960 / 1 / 4032 | Decode | `commit.cc` 报 IntAlu 无可用 FU，tick 3,055,579,500 | 3,300,000,000 | 通过，5.121488 ms，30 条命令 |
| 960 / 1 / 4032 | Cross | `faults.cc` 报未映射地址 `0x42668580`，tick 47,253,500 | 100,000,000 | 通过，53.914343 ms，30 条命令 |
| 320 / 1 / 1280 | Prefill | 段错误，回溯至 O3 `IEW::dispatchInsts` | — | 通过，37.869834 ms，无 Decode |
| 960 / 1 / 4032 | Serial | 段错误，回溯至 O3 `DependencyGraph::pop` | — | 通过，56.633259 ms，30 条命令 |
| 320 / 1 / 1280 | Serial | 达到 2,000,000,000,000 tick，7 条命令，0 条已提交 MatrixOP | — | 原时限内通过，41.056139 ms，30 条命令 |

三项截断复查均到达设定上限。两个 Decode 完整复查分别绑定到主机逻辑 CPU 18 和 22，各自的四通道刷新违约数均为 0。两次模拟在 `config.ini` 的九个模拟核上都能找到 IntAlu 和 FloatMemWrite。故障提示不足以证明缺失功能单元。初跑和复查均使用 46 字节的绝对客体文件路径。现有证据尚不能确定故障根因，也不能证明绑定 CPU 已解决问题。

初跑与上述独立完整复查使用同一执行文件，原始清单记录了以 `21299a0` 为基线的开发中工作树。下列 SHA-256 标识这次测量快照。后续修改的工作树应另建清单。

| 项目 | SHA-256 |
|---|---|
| 客体 ELF | `e040383b8792b1e6bbc77017f7a245ceff6ef777c3f08978b2e820cf30c177d0` |
| gem5.fast | `a24a905c01b23fcdd722832c043ba92a8675e41b49b40b098903b3041d42ac05` |
| SE 脚本 | `e8401d9e1aec22c1e674887de3e12e974353c12d8f5fe93271f5f9f7c7443192` |
| provenance.json | `82b151a22a10b135fbaaacc9b9e24e27143eb2d88eb8cbc74043b87b0d1c83e7` |

原始清单和日志保留在实验机本地 `build/p61/experiment-15ceee106817e7e42123dfd6`、`build/numeric/repeat1-*`、`build/numeric/retry-full`、`build/retry-shapes` 和 `build/retry-serial-320`。初跑目录保留了未完成标记。汇总只接收带完整收据的运行，要求同一来源清单、ELF、模拟器、参数和四项输出文件的摘要一致，并拒绝同一配置的重复成功记录。三次截断复查和六次失败都不参与计时。

[归档](p61_pairs.json)包含 12 组计时、六次失败的分类及日志摘要，完整对照见[验证报告](P61_VALIDATION.md)。当前源码重建的两层驱动、模型清单和部署计划均与测量快照逐字节一致，完整词表客体也复现了原 ELF。以下命令只检查文件，不启动模拟器。重建归档需要实验机保存的原始收据，最后一条核验命令可单独运行。

```bash
work=$(mktemp -d "$PWD/build/recheck.XXXXXXXX")
python3 -B experiments/placement/p61_pairs.py --out "$work/rechecked.json" \
  build/p61/experiment-15ceee106817e7e42123dfd6 build/numeric/retry-full \
  build/retry-shapes build/retry-serial-320
cmp "$work/rechecked.json" experiments/placement/p61_pairs.json
python3 -B experiments/placement/p61_pairs.py --check experiments/placement/p61_pairs.json
```
