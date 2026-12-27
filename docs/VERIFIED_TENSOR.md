# 从 ACE 编译计划到 DIMM-PIM 联合执行

这条路径回答一个具体问题。给定模型、分片和 Prefill 长度，编译器选了哪些内核，程序里实际链接了哪些函数，执行时各核提交的工作量能否对上。默认只读已有数据。以下命令从仓库根目录启动，输出目录需新建。

## 1. 无需远程机器就能检查的部分

使用 Python 3.11 或更新版本。下面的规划和静态测试不需要权重、NumPy、LLVM、SDE 或 gem5。

```bash
export PYTHONPATH="$PWD/python"
python3 -B -m ace_compiler tensor-plan --config models/qwen2.5-7b.json \
  --tensor-parallel 4 --ffn-tensor-parallel 8 --prefill-threads 8 --valid-rows 17
bash scripts/check_tensor.sh
```

PowerShell 可先设置 `$env:PYTHONPATH="$PWD\python"`，再用 `python -B -m ace_compiler` 执行相同子命令。省去 `--valid-rows` 可同时查看 16、32、64 行三个桶。输出按**一个 Transformer 层、一个 Prefill 块**计。输入行数只接受 1 至 64，长提示词由运行时切块。

| 有效行数 | 补齐后行数 | 注意力域工作组 | Q/K/V/O 局部 M | FFN 工作组 | Gate/Up/Down 局部 M |
|---:|---:|---:|---:|---:|---:|
| 1–16 | 16 | 1×4 | 16 | 1×8 | 16 |
| 17–32 | 32 | 2×4 | 16 | 1×8 | 32 |
| 33–64 | 64 | 2×4 | 32 | 1×8 | 64 |

每组独立覆盖全部分片。O 和 Down 按 K 切分，按固定顺序归约 FP32 部分和，残差只加一次。ACE 和 DIMM-PIM 使用同一份 panel32 权重，局部 K 分片仍保留物理全 K 的面板间距。V 在最后一个 K 块融合 KV 写出，因此 K 分块必须整除。

## 2. 从头运行一个非零示例

`13950hx` 的独立工作树位于 `~/workspace/ACE-Compiler-p90-codex`，同级的 `gem5` 为已配置的模拟器。`hepout` 使用 `~/workspace/ACE/ACE-Compiler-p90-codex`，编译和运行走 Slurm 计算节点。两边都不需要 sudo。脚本会加载 `scripts/framework_env.sh` 并编译 `ace-opt`。

```bash
# 13950hx
bash scripts/check_tensor.sh --sde

# hepout，在登录节点提交
srun --input=none -p hepnodes -c 4 --mem=12G --time=00:20:00 bash scripts/check_tensor.sh --sde
```

脚本打印 `Tensor verification directory`，对应 `build/verify-tensor.*/example`。在这个目录里查看 `cfg.json`、`reqs.json`、`bundle/plan.json`、`sde/result.json`、`sde/graph.json` 和 `sde/oracle.json`。示例使用两层 H256、FFN512、8 个 Q 头、4 个 KV 头、BF16 非零合成权重和 3 个请求，便于直接核对中间结果。

| 调度轮次 | ACE Prefill 请求 | 有效行 | 已就绪的 Decode 请求 | 观察点 |
|---:|:---|---:|:---|:---|
| 0 | 1 | 4 | 无 | 第一个完整前缀 |
| 1 | 2 | 6 | 1 | 第一次跨请求配对 |
| 2 | 3 | 17 | 2、1 | Q 走 M16，Gate 走 M32 |
| 3 | 无 | 0 | 2、3 | 请求 3 进入 Decode |
| 4 | 无 | 0 | 1、2 | 双请求批次 |
| 5 | 无 | 0 | 1 | 完成本轮工作 |

每个请求在完成自己的 Prefill 和 KV 发布后才能进入 Decode。首个输出 token 来自 Prefill 末尾的采样，后续 token 才需要 Decode。单个提示词可以检查跨阶段交接。若要观察同一时段的两类工作，需要已有可解码请求和另一个 Prefill 请求。

`sde-cross` 与 `sde-serial` 使用相同输入，比较捕获文件，并对照分片与未分片两种 NumPy 参考。SDE 可检查数值及执行顺序。只有要核对模拟器的硬件计数或物理交叠，且没有适用的旧记录时，才在已配置 gem5 的 13950hx 上运行 `bash scripts/check_tensor.sh --gem5`。它会先检查模拟器源码，再建立一个新目录，执行一次联合 O3 功能检查。

## 3. 复核保存的运行

`R` 指向示例根目录。以下命令仅读取文件。选择已有的 `sde` 或 `o3` 路径。独立的 `verify-tensor` 不需要 NumPy，`check_tensor_path.py --audit` 还会用 NumPy 从保存的权重和捕获重新计算参考。

```bash
export PYTHONPATH="$PWD/python"
R=/path/to/example
python3 -B -m ace_compiler verify-tensor --bundle "$R/bundle"
python3 -B -m ace_compiler verify-tensor --bundle "$R/bundle" --result "$R/sde/result.json"
python3 -B tests/framework/check_tensor_path.py "$R" --audit

# 已有 gem5 捕获时
python3 -B -m ace_compiler verify-tensor --bundle "$R/bundle" --result "$R/o3/result.json"
python3 -B tests/framework/check_tensor_path.py "$R" --audit --gem5
python3 -B -m ace_compiler graph --bundle "$R/bundle" --result "$R/o3/result.json" \
  --out "$R/verified-graph.json"
```

`graph` 是唯一需要新输出文件的命令。`epochs[].prefill_dispatch.projection_kernels` 是根据编译计划、已记录的行数和运行网格恢复的符号。`tensor_dispatch.kernels` 给出公共形状和分块表。`decode_dispatch.body_commands` 只统计层内投影和注意力命令，单独放到 PIM 的输出头另计。执行图没有逐条指令时间戳。

`verify-tensor --result` 接受框架 `run` 或 `replay` 保存的结果。它核对请求、模型、原始输出、执行记录和调度依赖。SDE 输出 `counters_checked=false`，每个工作线程的指令量是预测值。gem5 使用首段 ROI 的 `commitStats0`，逐核核对 MatrixOP、MatrixMov，并复核已有的 DDR、PIM MAC、刷新、KV 可见性和工作量检查。CPU ACE Decode 与 Prefill 共用计数器，当前不接受这种组合的独立 Prefill 归因。

示例的 `gem5-cross` 采用 8 个 Prefill 工作核和 1 个 Decode 核，私有 L2 为每核 1 MiB、16 路。共享 DDR5 四通道、rank 级 DIMM-PIM、`--pim-detail --pim-quantum-divisor 8 --pim-cacheable-io`。模拟器将向量和输出一致性、KV 发布及栅栏计入时序。`paired_in_flight_ticks` 与 `pimPrefillOverlapTicks` 一致时支持模拟器中发生交叠。两者都不能直接换算成相对于串行的净加速。

## 4. 构建 Qwen2.5-7B 尺寸的投影

在 13950hx 或 hepout 的计算节点上执行。`--timing-only` 避免导入完整模型权重。后面的 SDE 检查会直接链接保留的三个目标文件，使用单独构造的非零输入和权重。已有相同构建与验证记录时，直接执行 `--audit` 即可。

```bash
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
bash scripts/build_ace_compiler.sh
W=$(mktemp -d "$PWD/build/ace-7b.XXXXXXXX")
python3 -B -m ace_compiler build --config models/qwen2.5-7b.json --out "$W/bundle" \
  --placement shared --fast-runtime --tail-tiles --timing-only \
  --tensor-parallel 4 --ffn-tensor-parallel 8 --tensor-auto-plan
python3 -B -m ace_compiler verify-tensor --bundle "$W/bundle"
python3 -B tests/framework/check_tensor_objects.py --bundle "$W/bundle" --out "$W/probe"
python3 -B tests/framework/check_tensor_objects.py --bundle "$W/bundle" --out "$W/probe" --audit
```

H≤256 时使用稠密输入。更大维度在每行选一个非零 K 位置，包含首尾边界。内核仍执行完整 GEMM。对 TP4/FFN8 的 7B 维度，每个 M 有 40 个投影分片，三个 M 共检查 9,576,448 个输出元素。它可以检查分片寻址、尾块、V 的 BF16 转换和偏置。对真实权重的逐 token 精度与完整模型延迟需要另行陈述。

### 选项与约束

| 选项 | 作用 |
|---|---|
| `--tensor-auto-plan` | 按本地形状生成 K、N 和打包步长。默认模式为 `auto`。也接受 `n0_odd`、`qkv_single_odd`、`all_single_odd` 以读取已有对照配置。 |
| `--tensor-l2-bytes` | 自动规划的每核 L2 目标，默认 524288。以字节传入 1024 至 2³¹ 之间的二次幂。非默认值在 gem5 中要求 `--private-l2`，并核对每核 `config.ini`。分块预算分母 8 与真实 16 路相联度分别记录。 |
| `--tensor-align-apack` | 单独请求局部 BF16 打包区 64 字节对齐。默认关闭，以保留原有目标码。可配合自动或手工方案。对齐带来的性能变化尚未测定。 |
| `--tensor-n-block 0` 或 `256`、`--tensor-group-panels`、`--tensor-prefer-single-k` | 手工方案，与自动规划互斥。对齐可开启。 |
| `--tensor-movement-timing` | 受限的 TP4/FFN8 工作量计时模型。其标定范围限于 7B、共享权重、512 KiB L2 和原有对齐设置。 |

`plan.json` 中的 `tensor_auto_plan.version` 为 3。旧版 v1 和 v2 仍可读取。`verify-tensor` 需要新 `tensor_lowering` 记录，它在自动规划或显式对齐时产生。保留整个 bundle，尤其是 `tensor_m{16,32,64}.opt.mlir`、同名 `.o`、`tensor_kernels.h` 与 `stage_profile.h`。优化 IR 按当前 `ace-opt` 的标准打印格式解析。链接检查只支持当前 LLVM 生成的 x86-64 ELF、未剥离符号和运行时回调的直接相对调用。它按每个链接地址重算调用偏移，再比较 21 个函数的全部字节。

## 5. 解释指令数与打包范围

设每个工作者的局部形状为 `m,n,k`，K 分块为 `kb`，K 段数为 `S=ceil(k/kb)`，实际 N 条数为 `R`，每 K 对分配 `c` 个 64 字节槽。对当前 BF16 代码生成模板，以下各量可独立核算。

| 量 | 每次调用的值 |
|---|---|
| MatrixOP | `m·n·k / 512`，每条 TOP2BF16PS 对应 16×16×2 个 MAC |
| 打包 MatrixMov | `(m/16)·(k/32)·33·R`，含一次清零、16 次列插入和 16 次行读出 |
| 累加器初始化与写出 | `(m/16)·(n/16)·17·S`，V 最后一段改用转换指令，仍属 MatrixMov |
| 偏置和部分和载入 | `(m/16)·(n/16)·16·(S−1+bias)`，有偏置时 `bias=1` |
| 释放 | 每个函数一次 TILERELEASE，计入 MatrixMov |
| 局部打包区跨度 | `32·c·kb` 字节，含未写入的填充槽 |
| 局部有效载荷 | `2·m·kb` 字节 |

比较候选 N 分条时，额外扫描与写入的有效字节为 `(R−1)·4·m·k`。旧策略采用含填充的跨度评分 `(R−1)·(2m+32c)·k` 与部分和节省上界 `(S−1)·8·m·n` 比较。`tensor-plan` 分别列出这两个打包量。它们描述循环与地址跨度，不能当作实测 DDR 流量或缓存命中率。`avoided_pack_matrix_mov_vs_n256` 只改变 N 分条，保持网格和 K 不变。用相同指令总量的两个方案无法单独证明缓存机制。

## 6. 保留历史 P8 对照

不需要为旧窗口重做采样。先将已有内核和窗口解压到独立目录，保留原始子目录结构。可把两类路径指向同一个根目录。核对工具按 `fixture.json` 的摘要匹配，检查每个捕获的原始记录与原版 P8 校验规则，按真实分块还原逐核指令量。旧压缩包仅保留驱动的摘要，无法重新检查缺失的链接文件。

```bash
python3 -B experiments/placement/p8_tensor_audit.py \
  --fixtures /path/to/retained-kernels --captures /path/to/completed-captures
```

若需要检查新选项是否传入 P8 驱动，可在 13950hx 上运行以下 H128 功能用例。P8 固定使用 512 KiB 私有 L2。目录必须是新的，原来的冻结结果无需移动。

```bash
source scripts/framework_env.sh
T=$(mktemp -d "$PWD/build/fixture.XXXXXXXX")
python3 -B experiments/placement/p8_fixture.py tiny "$T/tiny" --tensor-auto-plan --tensor-align-apack
python3 -B experiments/placement/p8_fixture.py sde "$T/tiny"
```

完整框架离线回归用 `bash scripts/check_framework.sh --offline`。该命令加载 NumPy，关闭 SDE 和 gem5，已有 `ace-opt` 时也检查真实 IR。历史 P5/P6 源码核对需要本地 Git 对象 `1ed41e5`。功能回归用 `bash scripts/check_framework.sh`。仅在需要新的联合仿真时使用显式的 `--gem5`。
