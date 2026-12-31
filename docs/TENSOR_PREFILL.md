# 多核张量分片和跨请求 Decode

当前实验主线使用 x86 ACE 做 BF16 Prefill，DDR5 DIMM-PIM 做 Decode。每个请求完成整个提示词的所有层、发布 KV 并得到第一个 token 后，才能进入 Decode。不同请求可以交错。NPU 和 LPDDR5X 的时序仍缺少独立硬件校准。

## 配对 TP8

[当前 TP8 入口与复现步骤](../experiments/p96/README.md)采用每个 KV 头两个工作线程、单行组及八路 FFN。该目标使用含 0019 的模拟器，每个工作线程配备 512 KiB 私有 L2。`--tensor-parallel 8` 和 `--paired-gqa-tp8` 为同一参数的两种写法。下文保留完整 GQA 分组的旧网格约束与复现实例。

## 实验入口

在实验机 ACE-Compiler 根目录运行。需要加载 ACE 工具链和包含 [0017](../third_party/gem5-patches/README.md) 的 gem5。先使用小模型验证，再用同一份请求对照各网格。下列命令创建独立输出目录。

```bash
source scripts/framework_env.sh
work=$(mktemp -d)
python3 -B - "$work" <<'PY'
from pathlib import Path
from ace_compiler.framework import read, write
import sys
root = Path(sys.argv[1])
cfg = read(Path("models/qwen-tiny-cross.json"))
cfg.update(hidden_size=256, intermediate_size=512, num_attention_heads=8,
           num_key_value_heads=4, num_hidden_layers=2)
write(root / "cfg.json", cfg)
write(root / "in.json", [
    dict(id=1, prompt=[3, 9, 2], max_new_tokens=4),
    dict(id=2, prompt=list(range(65)), max_new_tokens=2)])
PY
python3 -B -m ace_compiler build --config "$work/cfg.json" --placement shared \
  --fast-runtime --tensor-parallel 4 --out "$work/tp4"
python3 -B -m ace_compiler run --bundle "$work/tp4" --requests "$work/in.json" \
  --slots 2 --prefill-threads 8 --decode-thread --prefill-slice-layers 1 \
  --engine gem5 --num-cores 9 --private-l2 --pim-detail --pim-quantum-divisor 8 \
  --pim-cacheable-io --verify --out "$work/checked"
python3 -B -m ace_compiler graph --bundle "$work/tp4" \
  --result "$work/checked/result.json" --out "$work/graph.json"
```

`build` 决定每组的张量分片数 T。`run`、`replay` 和 `serve` 通过 `--prefill-threads P` 设置 Prefill 总线程数，包含主线程。独立 Decode 线程额外占用一个核。`memory-plan` 同时接受 T 和 P，估算 CPU 工作区并从选择性复制预算中扣除。张量分片支持 SDE 和 gem5，常驻服务使用 SDE。普通 host 路径仅供单线程 Prefill 参考。带 `--timing-only` 的构建只存放占位文件，运行需要显式 `--fast-zero-weights`，无法用于精度验证。

| 满块网格 | 构建参数 | 运行参数 | 每个工作者负责的 7B 行数与头数 |
|---|---|---|---|
| 4×1 | `--tail-tiles` | `--prefill-threads 4` | 16 行，28Q / 4KV |
| 2×2 | `--tensor-parallel 2` | `--prefill-threads 4` | 32 行，14Q / 2KV |
| 1×4 | `--tensor-parallel 4` | `--prefill-threads 4` | 64 行，7Q / 1KV |
| 2×4 | `--tensor-parallel 4` | `--prefill-threads 8` | 32 行，7Q / 1KV |

同一个 TP4 模型包可用于后两行。先把有效 M 补到 16、32 或 64，再启用 `min(P/T, M/16)` 组。短尾块可以停用部分行组，保留完整头分片。没有 M=8 的 ACE 内核。M 切分可选 `--attention-order contiguous` 和 `--attention-order zigzag`。两者在注意力后增加相同的同步点，便于隔离行分配的影响。Zig-Zag 配对有效行 i 和 valid−1−i，奇数居中行仅执行一次。默认 `fused` 保留原来的连续分配和两阶段执行。

## 编译器和运行时约定

1. [分片规划](../python/ace_compiler/prefill.py) 检查完整 GQA 组和 32 列面板对齐。模型包中的 `plan.json` 保存本地宽度、物理面板步长、部分和字节数及归约顺序。打开模型包时重新计算并校验该计划。
2. [内核生成](../python/ace_compiler/tensor_kernels.py) 为每种 M 编译七个投影。Q/K/V/Gate/Up 沿输出列分片。RoPE、KV 打包和因果注意力处理同一组头。O/Down 分别沿 D 与 FFN 的 K 维分片。MLIR 静态步长视图保留相邻面板间的完整 `K × 32` 元素跨度，首地址位移为 `rank × local_K × 32`。没有为张量并行额外复制投影矩阵，显式选择的主机副本仍由放置策略决定。
3. [层执行](../runtime/ace_tensor.c) 按完整隐藏维度做 RMSNorm。只有一个行组时，各头分片直接消费自己的 KV。有多个行组时，所有工作者先写完当前层的有效 KV，随后才允许读取同一块的早期行。发布给 PIM 的时刻仍由请求级调度器控制。
4. O 和 Down 各执行一次确定顺序的 FP32 归约。每个工作者负责若干完整输出行，按分片编号累加局部和，再加一次残差。两个投影复用同一块 `T × 64 × D` 缓冲。图中每层保持七次逻辑投影回调，`epochs[].prefill_dispatch` 给出每个分片区间的网格、局部行数、同步和归约工作量。gem5 用每核提交的 MatrixOP 计数检查实际参与的工作者。
5. [跨请求调度](PREFILL_CADENCE.md) 通过 `--prefill-slice-layers K` 在层片边界接入后续 Decode 批次。每个批次内部仍使用异步命令环。每一片完成后同步提交，K 固定，未实现任意时刻持续补入新批次。

## 功能验收和数值解释

[验证记录](../experiments/placement/p5_tensor_checks.json) 包含模型形状、请求、校验结果及仿真器摘要。下列检查使用确定性合成 BF16 权重。

- 真实 7B 矩阵形状的七个独立投影在 T=2、4 和 M=16、32、64 下覆盖全部分片，共 126 次调用。构造的每行单非零激活用于定位地址和步长错误。另用真实 7B 层宽、28Q/4KV、1 层和 256 词表运行稠密非零权重，提示长度 3 和 64。SDE 的 1×4 串并输出相同，最大 logits 误差为 1.91×10⁻⁶，KV 误差为 0。
- 2 层 H256、8Q/4KV 的 2×4 共享通道、2×2 选择性复制及 4×1 Zig-Zag 在 gem5 O3 与各自 SDE 上均逐字节一致。三者给出相同 token，累计 221,184 条 MatrixOP。9 核用例的前四个核各提交 36,864 条，随后四个核各 18,432 条，Decode 核为 0。短块使用 1×4，完整块使用 2×4。这三组配置同时改变了多个变量，仅供正确性检查。
- 28 层 H128、4Q/4KV 的深度测试检查 1×4 配合 K=0 和 K=4。两种调度捕获的 logits、token 和全部 KV 逐字节一致。与同一 K 分片顺序的独立 NumPy 参考相比，最大 KV 误差为 0，最大 logits 误差约为 5.96×10⁻⁸。相对原始未分片、残差预累加顺序，最大 KV 差异为 0.03577，超过 0.01，贪心 token 仍一致。整网质量需要真实检查点再验证。

`--verify` 在原 0.01 容差下用逻辑行主序矩阵验证所选分片的 FP32 累加顺序和残差，再对同一包的两种调度及 gem5 做逐字节比较。TP 路径还保留 `unsplit_reference`，单独报告与原始未分片顺序的差异。跨分片度比较时应同时查看这两个字段。AVX10 SwiGLU 对靠近 BF16 舍入中点或负向超出指数拟合范围的值做标量复核。这会增加运行开销，旧版性能基线需要用同一版本重新采集。

```bash
export ACE_TEST_FRAMEWORK=1 ACE_TEST_TENSOR_7B=1 ACE_TEST_TENSOR_GEM5=1
python3 -B -m unittest -v tests.framework.test_tensor_kernels \
  tests.framework.test_tensor_prefill tests.framework.test_tp_matrix
```

## 性能优化起点

使用[实验矩阵](../experiments/placement/TP_MATRIX.md)固定请求、核心预算、权重放置和层片边界。先在 4P+1D、共享四通道下比较 4×1、2×2、1×4。再固定网格改变 K 和放置，最后增加到 8P+1D。默认 64 个组合是实验计划，覆盖 12 个不同模型包。SDE 只作功能检查。采集吞吐、TTFT、TPOT 时使用无捕获的 gem5 回放，分开记录主机读写、控制器阻塞、PIM 真正重叠时间和每核工作量。

| 28 层 H128 的 1×4 回放 | 共享四通道 | G=S=4 | G=S=14 | G=S=14 加 12.5% 副本预算 |
|---|---:|---:|---:|---:|
| K=0 实际配对批数 | 1 | 1 | 1 | 1 |
| K=4 实际配对批数 | 7 | 6 | 4 | 4 |

该回放中两条 64 行请求同时到达，分别生成 9 和 1 个 token。非零错层距离 S 要求起始层小于 L−S，其余片段串行执行。全部 16 次串并回放的 token 哈希一致。上述配对数只反映调度，无法推断吞吐增益。

7B 满块的单个 FP32 部分和为 896 KiB。四个分片、两次归约，每层共写入 7 MiB 局部和，归约还需读取这些值并写回结果。实际经过 DRAM 的字节由缓存和一致性行为决定。每核单个 Gate 或 Up 的 FP32 输出为 1,184 KiB，SwiGLU 的 BF16 输出为 592 KiB，均超过该配置的 512 KiB 私有 L2。按头分工能均分理论注意力工作量，周期差异、主机读取降幅和总线占用仍需测量。
