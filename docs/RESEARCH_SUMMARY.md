# ACE-Compiler 研究成果总览报告

> **项目名称**：面向大语言模型推理加速的 x86 ISA ACE 代码生成与编译器–微架构协同优化研究  
> **研究方向**：x86 ACE v1.15（Prefill GEMM）+ DDR DIMM-PIM（Decode GEMV）异构并行编译与协同流水线  
> **代码仓库**：`https://github.com/ScourgeStar/ACE-Compiler.git`（基线提交 `5b325ca`，本地 / GitHub / `13950hx` 三端一致）  
> **实验平台**：`ssh 13950hx`（Intel SDE `-future-ag` + LLVM 24 `acev1` + 周期精确 `gem5 v26.0` O3 `ace-v1-ddr-pim` 分支）  
> **投稿目标**：CCF-A 体系结构/微架构期刊（主冲 **ACM TACO**，兼顾 **ESWEEK 2027 → IEEE TCAD / ACM TECS**，截稿不晚于 2027 年 6 月）  
> **文档日期**：2026-12-10  

---

## 1. 研究背景与核心问题

大语言模型（LLM）自回归推理存在显著的两阶段计算–访存割裂：

- **Prefill 阶段（Compute-Bound，GEMM 主导）**：多 token 并行处理，算术强度高。x86 新一代外积矩阵扩展 **ACE v1.15**（Palette 2，8 个 `16×16×32b` 累加 Tile 寄存器与 AVX10 512-bit `ZMM` 紧密耦合，无 `TILELOADD/TILESTORED`）采用 `4×2` 多 Tile 寄存器核时可将向量加载比降至 `0.75` 次/外积，高度契合 Prefill 计算。
- **Decode 阶段（Memory-Bound，GEMV 主导）**：逐 token 生成导致权重复用极低，单 token 仅激活 ACE Tile 的 `1/16`（`6.25%`）有效行，受限于单机 DDR 带宽。
- **核心路线**：构建 **MLIR/LLVM 24 双支柱编译器 + 轻量异构运行时**，将计算密集型 Prefill 留在主机 CPU 的 ACE 矩阵引擎执行，将带宽受限型 Decode GEMV（线性投影与长上下文 KV-Cache Attention）下放至共享主机通道的 **DDR DIMM 级 PIM**（Rank / Bank-Group / All-Bank 级），在严格满足因果依赖的前提下实现 **“已完成 Prefill 块递交存内 Decode + 下一阶段 Prefill 异步重叠”**。

研究围绕四大核心科学问题展开并全部完成实证闭环：
1. **RQ1（分工边界）**：共享 DDR 控制器与总线约束下，CPU ACE 与 DDR DIMM-PIM 的精确盈亏与显式回退边界；
2. **RQ2（ACE 专属代码生成、算子融合与指令调度）**：面向 ACE Palette 2 的硬件转置打包、寄存器内尾声融合与软件流水线调度对单核 IPC 和 Cache 命中率的提升；
3. **RQ3（因果合法异构流水线选优）**：跨请求流水（Mode A）、子批层级交错（Mode B）与单 Prompt 分块递交（Mode C）在不同批大小与上下文长度下的最优相图；
4. **RQ4（编译器–微架构协同增益与规模化泛化）**：静态代价模型、物理通道隔离与零拷贝 KV 发布机制在真实稠密/MoE 模型及万级生产 Trace 上的 SLO Goodput 与尾延迟收益。

---

## 2. 系统架构与核心工程交付物

```mermaid
flowchart LR
    subgraph Frontend["模型配置与前端生成 (LLVM/MLIR + LIBXSMM 混合范式)"]
        HF["HF config.json<br/>(Qwen2.5-7B / Tiny / Mixtral-8x7B)"] --> Emit["emit_model_mlir.py<br/>(按模型生成精确形状 MLIR + ABI 胶水)"]
    end
    subgraph Compiler["ACE-Compiler (Out-of-Tree C++20 MLIR + LLVM 24 acev1)"]
        Emit --> Part["ACEDDRPIMPartition<br/>(Roofline 代价模型 + 互补物理通道掩码 + 2次幂切分)"]
        Part --> Block["ACEPrefillTileBlocking<br/>(4x2/2x4/1x8 + L2 K-Block + TILEMOVCOL 打包 + 防冲突填充)"]
        Block --> Fuse["ACEEpilogueFusion<br/>(TCVTROWPS2BF16L/H+VORPS 直写 PIM KV & Bias/Res/Act 融合)"]
        Fuse --> Sched["ACEScheduleAndPrefetch<br/>(2x K-Unroll SWP + Load/TOP 交错 + 距离感知 PREFETCH_T0)"]
        Sched --> Prof["ACEAccessProfileEmission<br/>(导出 ace.schedule_plan / L2 访存轮廓 / Epoch-Staged 门控)"]
    end
    subgraph Exec["统一 C11 运行时 (libace_hetero_rt.a) + 周期精确硬件协同平台"]
        Prof --> AOT["AOT ACEv1 核库<br/>(0 Tile Spill) + AVX10.2 非矩阵核"]
        AOT --> CPU["x86 O3 + ACE v1.15 + AVX10.2<br/>(Prefill 通道池 Pool 0)"]
        Prof --> DB["AcePimDoorbell MMIO<br/>(异步多核层派发 + Rank FIFO)"]
        DB --> PIM["DDR4/DDR5 DIMM-PIM<br/>(Decode 通道池 Pool 1)"]
        CPU -- "Zero-Copy Ping-Pong / Epoch-Staged KV" --> PIM
    end
```

### 2.1 双支柱 MLIR/LLVM 24 编译器（`ACE-Compiler`）
- **自定义 MLIR `ace` 方言与优化器（`tools/ace-opt`）**：定义 `!ace.tile`、外积计算、KV 发布、PIM GEMV 描述符与 `ace.schedule_plan` IR，完整对接 LLVM 24 `@llvm.x86.acev1.*.internal` 后端降级。
- **五大核心优化 Pass**：
  - *支柱一（ACE 深度代码生成）*：`ACEPrefillTileBlocking`（`4×2`/`2×4`/`1×8` 分块、外提 `LDTILECFG`、`TILEMOVCOL` 硬件转置打包、Cache-Set 防冲突填充、蛇形遍历）、`ACEEpilogueFusion`（`TCVTROWPS2BF16L/H+VORPS` 直写 PIM VNNI-2 KV；`TILEMOVROW` + `VADDPS`/`VMINMAXPS` 通用 Linear+Bias+Residual+Activation 融合）、`ACEScheduleAndPrefetch`（`2×` K-Unroll 双缓冲软件流水、Load/TOP 端口交错、`pfDist=8` 距离感知 `PREFETCH_T0`）。
  - *支柱二（异构划分与通道隔离）*：`ACEDDRPIMPartition`（基于 Roofline/PIM 静态代价模型输出互补物理 DDR 通道掩码、`2+2`/`1+3`/`1+1` 自适应切分、CPU/Serial 显式回退与 L2 脏行驱逐视界门控）、`ACEAccessProfileEmission`（静态导出访存轮廓、KV 发布点与 `ace.schedule_plan` 运行时契约）。
- **混合 AOT 核生成前端（`python/ace_compiler/emit_model_mlir.py`）**：吸收 LLVM + LIBXSMM 范式，直接读取标准 HuggingFace `config.json`（`models/qwen2.5-7b.json`、`qwen2.5-tiny-verify.json`、`mixtral-8x7b.json`）生成零 Tile 溢出的静态核库（`lib*_ace_kernels.a`）。

### 2.2 统一 C11 异构运行时与 AVX10.2 非矩阵算子库（`runtime/`）
- **异步异构运行时（`libace_hetero_rt.a`）**：封装 `AcePimDoorbell` MMIO 异步提交与轮询、全层 Dense/MoE（Coupon-Collector 期望激活专家数 $E_{\text{act}}$）Decode 描述符提交、**Zero-Copy Ping-Pong 物理通道角色轮换**与 **Epoch-Staged KV 发布**，以及完整 12 阶段 Transformer 层执行引擎。
- **Phase-2 全套 AVX10.2 向量化非矩阵核（`runtime/ace_nn_ops_avx10.c`）**：实现 5 项全向量化非矩阵算子——`SwiGLU`（FP32 `SiLU(Gate)*Up → BF16`）、Flash-Tiled `Prefill GQA Causal Attention`（`4×16` 寄存器分块直读融合 V-Cache）、`RMSNorm`、共享表 `NeoX RoPE` 与 `VNNI-2 K-pack`。

### 2.3 周期精确 `gem5 v26.0` O3 + DDR DIMM-PIM 协同仿真平台（8 个独立补丁）
基于 `gem5 v26.0.0.0` 构建干净的 `ace-v1-ddr-pim` 分支，补丁归档于 [third_party/gem5-patches/](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/third_party/gem5-patches/README.md)：
- **Patch `0001–0003`**：ACE v1.15 Palette 2 完整 O3 微架构建模（`numPhysMatRegs=64`、流水化 `MatrixOP`/`MatrixMov`、XSTATE/XFD、`WORKBEGIN`/`WORKEND` ROI 统计）。
- **Patch `0004`**：在 `DRAMInterface` 内嵌周期精确 JEDEC DDR4/DDR5 DIMM-PIM 引擎（支持 `rank`/`bank_group`/`all_bank` 三种粒度、共享 CA/DQ 总线、单行缓冲冲突与刷新延迟约束、可选 Dual-Row-Buffer 硬件上界及 10 项原生 `DRAMStats`）。
- **Patch `0005–0006`**：实现 EVEX `TCVTROWPS2BF16L/H`、`VPORD`/`VORPS`、`TILEMOVCOL` 及 512-bit FP32 ALU（`VADDPS`/`VMINMAXPS`）。
- **Patch `0007`**：实现不可缓存 MMIO `AcePimDoorbell` BAR（`PA=0x80000000`）与 per-rank `pimQueue` FIFO 异步队列，支持单仿真内真实多核层并发与物理通道隔离（`PartitionedChanneledMemory`）。
- **Patch `0008`**：补齐完整 EVEX.512 AVX-512F / AVX-512BF16 / AVX10.2 向量计算指令集（`VFMADD231PS`、`VDIVPS`、`VSQRTPS`、`VCVTNEPS2BF16`、整数位运算与移位等）及真实 O3 功能单元映射。
- **Patch `0009`**：新增 `AceNpuAccelerator`（真实 `DmaDevice` MMIO + DMA 主控器件，映射至 `PA=0x80001000` 并直连 `membus`），配合 gem5 原生 `LPDDR5_6400_1x16_BG_BL32` 8 通道（128-bit `102.4 GB/s`），实现周期精确 **CPU (AVX10.2) + NPU（集成/独立 PCIe Gen5/CXL 3.0）+ DDR5/LPDDR5X-PIM** 三引擎单仿真协同。

### 2.4 多层级数值正确性验证闭环（Gate 1A / 1B / 1C）
- **Intel SDE (`-future-ag`) 全图端到端验证**：2 层 `Qwen2.5-Tiny`（Prefill → Ping-Pong KV → 2 步 Decode）相对纯 FP32 参考实现 Prefill **`max_abs_diff = 0.000000`**（位精确），Decode **`rel_l2 = 1e-6`**；全部 5 项 AVX10.2 非矩阵核 gem5 O3 单元测试误差 **`< 3.58e-7`**。
- **跨仿真器位一致性**：`Qwen2.5-7B`（DDR5 / DDR4 全部模式）在 Intel SDE 与 gem5 O3 间输出校验和 **`h0 = -0.1201`** 完全一致；`Mixtral-8x7B`（Gate 1C 与全部 5 组 gem5 O3）输出 **`h0 = -0.1400`** 完全位一致。

---

## 3. 四大阶段实测成果汇总（Exp 1 – Exp 4）

### 3.1 Exp 1：支柱一 ACE 代码生成、专属算子融合与指令调度可控消融
完整数据见 [PILLAR1_ABLATION_REPORT.md](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp1_pillar1_codegen/results/PILLAR1_ABLATION_REPORT.md)（DDR5-4ch 与 DDR4-2ch 双平台一致验证）：

| 实验套件（gem5 O3 `DDR5-4ch`） | 基线 (`V0` / Unfused) | 最优优化版本 | 核心指标变化 | 加速比 |
| :--- | :--- | :--- | :--- | ---: |
| **Suite A：动态按需打包**（`64×512×512`） | `699.0 us`（`48.0 GF/s`，`1.12M` insns） | **`V1_tilemovcol`**（`TILEMOVCOL+Pad`）：`266.0 us`（`126.1 GF/s`） | 动态指令削减 **5.6×**（`1.12M → 0.20M`） | **2.63×**（DDR4 `2.65×`） |
| **Suite B：`Qwen2.5-7B kv_proj` 5 步递进消融**（`64×512×3584`） | `V0_base`：`1537.0 us`（`152.8 GF/s`，IPC `0.45`） | **`V4_full_fused`**（`TILEMOVCOL` + `2×SWP` + `PREFETCH_T0` + `TCVTROWPS2BF16` 直写 PIM KV）：`649.0 us`（**`361.9 GF/s`**） | IPC **`0.45 → 0.74`**；L1D 命中率（`V1 → V4`）**`1.5% → 26.8%`**；相比非融合重排 `V3_unfused_repack`（`755 us`）消除 `0.63M` 指令与 `-106 us`（**`1.16×`**） | **2.37×**（DDR4 `2.39×`） |
| **Suite C：通用 Linear+Bias+Res→BF16 融合**（`64×512×1024`） | Unfused：`374.0 us`（`1.04M` insns） | **`ACE Fused`**（`TILEMOVROW` + `TCVTROWPS2BF16`）：`230.0 us`（`291.8 GF/s`） | 动态指令减少 **3.85×**（`1.04M → 0.27M`），DRAM 读减 `-8.7%` | **1.63×**（DDR4 `1.61×`） |
| **Suite C：通用 Linear+Bias+Res+ReLU 融合**（`64×512×1024`） | Unfused：`467.0 us`（`0.59M` insns） | **`ACE Fused`**（`TILEMOVROW` + `VMINMAXPS`）：`235.0 us`（`285.6 GF/s`） | 动态指令减少 **2.19×**，写流量降 `-7.5%` | **1.99×**（DDR4 `1.95×`） |

---

### 3.2 Exp 2：候选异构流水线模式（Mode A / B / C）横向对比（46 组闭环 gem5 O3）
完整数据见 [EXP2_PIPELINE_MODES_REPORT.md](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp2_pipeline_modes/results/EXP2_PIPELINE_MODES_REPORT.md)，揭示**三项关键微架构发现**并锁定最优流水线相图：

1. **未隔离共享 DDR 全面负优化，Mode A 严格支配 Mode B**：`shared_ddr` 在所有多请求工况下均慢于串行异构（`0.96×–1.00×`，`384–499` 次行冲突）；`Mode B` 因将 Prefill 拆半导致权重重读翻倍且引入 `2L` 同步栅栏，全面落后于 `Mode A`（`0.80×–1.15×` vs `1.00×–1.38×`）。
2. **发现跨池脏 KV 回写反压异常并提出 Epoch-Staged KV 发布机制**：即使 Prefill 读流量已隔离在 Pool 0，直接将新 KV 写入正在执行 PIM Decode 的 Pool 1 会触发 L2 脏行驱逐碰撞（`2,170–5,306` 次主机写阻塞，拖慢 `+840–1,008 us`）。采用 **Epoch-Staged KV** 后冲突清零（`RowConf=0, HostBlk=0`），DDR5 `B=4, 16K` 加速比跃升至 **`1.35×`**（相对 `CPU-Only ACE` **`4.76×`**，达 Dual-Row-Buffer 硬件上界 `88%–98%`），DDR4-2ch `B=2, 16K` 跃升至 **`1.33×`**。
3. **重度 PIM 下静态 `2+2` 退化，自适应非对称 `1+3` 与单用户动态全通道 `Mode C` 胜出**：
   - `B=8, S=16K` 时静态 `2+2` 因 PIM 通道减半退化至 **`0.93×`**，自适应 **`1ch+3ch`** 取得 **`1.38×`**（较静态 `2+2` 提速 **`1.48×`**）；
   - 单用户长上下文（$B=1$，无并发异请求 Decode）采用 **`Mode C`（`TCVTROWPS2BF16` 融合 + 动态 4ch）**，较非融合静态隔离提速 **`1.16×–1.22×`**（`S=4K/16K`）。

---

### 3.3 Exp 3：2×2 编译器机制消融与静态代价模型残差审计（24 组闭环 gem5 O3）
基于**同一份 MLIR 源码**仅切换 `ace-opt` Pass 参数完成 6 大工况 × 4 组配置（`C0`/`C1`/`C2`/`C3`）实测，详见 [EXP3_ABLATION_REPORT.md](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp3_compiler_ablation/results/EXP3_ABLATION_REPORT.md)：

- **双支柱强超加性协同（Super-Additive Synergy `+51.3%` 至 `+57.7%`）**：
  - 仅开 KV 融合（`C1`）受限于 `shared_ddr` 行冲突仅获 **`1.03×–1.05×`**；
  - 仅开自适应通道隔离而保留非融合主机重排（`C2`），重排写流撞上忙碌的 PIM 池被阻塞 `3.37–4.68 ms`，导致端到端反而退化至 **`0.76×–0.90×`**；
  - 完整 **`ACE-Compiler`（`C3`：融合 + L2 视界门控 Epoch-Staged KV + 自适应隔离）** 将冲突清零（`0/0`），取得 **`1.43×`（R4）、`1.46×`（R5）、`1.37×`（R6）** 加速；在 100-Epoch 混合流量下平均加速 **`1.28×`**，**p99 Makespan 降低 `-28.6%`**、**p95 Prefill TTFT 降低 `-35.6%`**。
- **编译器代价模型高精度实证**：跨 DDR5-4ch 与 DDR4-2ch 多请求实测 **MAPE = `0.77%`**（最大相对误差 `1.76%` / `92.2 us`），策略与通道划分命中率 **`6/6 (100%)`**，$\epsilon = 1.8\%$ 残差覆盖率达 **100%**。

---

### 3.4 Exp 4：全尺寸稠密/MoE 模型实测、AVX10.2 优化、万级官方 Azure Trace 回放与敏感性分析

#### (A) 100% 未缩水 Qwen2.5-7B 12 阶段剖析与 Phase-2 AVX10.2 向量化（`DDR5-4ch` gem5 O3）
详见 [FULL_GRAPH_BREAKDOWN_REPORT.md](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp4_full_graph/results/FULL_GRAPH_BREAKDOWN_REPORT.md)：
- **揭示真实 JEDEC DDR5 `tREFI` 刷新饥饿崩溃边界**：在 100% 未缩水 Qwen2.5-7B（`233.05M` 参数/层）上，非隔离 `shared_ddr` 并发运行全层 PIM Decode 与主机 ACE Prefill 时，在 `~4.3 ms` 处触发 gem5 周期精确 JEDEC DDR5 致命异常（`dram_interface.cc:1457: Refresh was delayed so long we cannot catch up`）；而物理通道隔离（`2+2` / `1+3`）保持 `RowConf=0, HostBlk=0`，100% 保证刷新安全。
- **Zero-Copy Ping-Pong 通道轮换**：将 KV 交接延迟从 `124.9 us` 压缩至 **`0.17 us`（`734×`）**，跨池流量清零。
- **Phase-2 AVX10.2 定向非矩阵算子向量化**：5 项 Non-GEMM 算子整体提速 **`5.61×`**（`SwiGLU` **`7.30×`**、`GQA Attention` **`5.04×`**、`RoPE+Kpack` **`3.84×`**、`RMSNorm` **`3.06×`**），Non-GEMM 占比从 **`26.0%` 压降至 `5.9%`**，全层 Prefill TTFT 提速 **`1.27×`**（`120.7 → 94.9 ms`），单层削减 **`111.9M`** 动态指令。
- **端到端协同收益**：双引擎硬件均衡度跃升至 **`89.7%`（`B=64` 2+2）** 与 **`96.4%`（`B=128` 自适应 1+3）**；全层加速分别达到 **`1.67×`**（相对 P1 Serial；纯异构重叠 **`1.41×`**）与 **`1.77×`**（相对 P1 Serial；纯异构重叠 **`1.55×`**）。

#### (B) 100% 未缩水 Mixtral-8x7B MoE 泛化与 DDR4-4ch 真实硬件对照（10 组对称 gem5 O3）
详见 [EXP4_TRACE_MOE_SENSITIVITY_REPORT.md](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp4_full_graph/results/EXP4_TRACE_MOE_SENSITIVITY_REPORT.md)：
- **Mixtral-8x7B MoE（`E=8, Top-2`，`50.47 GFLOP`/层，`DDR5-4ch`）**：零修改编译且 0 Tile 溢出，Non-GEMM 仅占 **`5.0%`**，全部 5 组 gem5 O3 与 Intel SDE 位一致（`h0 = -0.1400`）；`B=32 2+2` 提速 **`1.17×`**，**`B=64 2+2`（编译器最优）** 达 `158.0 ms`/层、**`83.9%`** 双引擎均衡、**`1.38×`** 纯异构加速（`0/0` 冲突，优于 `1+3` 的 `1.20×`）。
- **DDR4-2400 4ch Qwen2.5-7B（AVX10.2）**：全部 5 组位一致（`h0 = -0.1201`）；`B=32 2+2` 提速 **`1.21×`**，**`B=64 2+2`（编译器最优）** 达 `92.2 ms`/层、**`95.7%`** 双引擎均衡、**`1.45×`** 纯异构加速（`0/0` 冲突），显著优于 `1+3`（`1.26×`，DDR4 单通道 Prefill 惩罚 `+18.9%`），实证通道切分须硬件感知自适应。

#### (C) 17,319 条官方 Microsoft Azure 生产 Trace 开放环路回放与敏感性（Calibration/Holdout 严格隔离，冻结 $\epsilon = 0.02$）
基于官方 [AzureLLMInferenceTrace_conv.csv](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp4_full_graph/traces/AzureLLMInferenceTrace_conv.csv)（10,000 留出请求）与 [AzureLLMInferenceTrace_code.csv](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp4_full_graph/traces/AzureLLMInferenceTrace_code.csv)（7,319 留出请求），共完成 180 组多步异步开放环路仿真：

| 工作负载与节点配置 | `CPU-Only` Peak | `Serial` Peak | `Static Iso` Peak | **`ACE-Compiler` Peak** | 相对 CPU / Serial | p95 TPOT 降幅 | `ACE` JEDEC 违规 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B (`DDR5-4ch`) `Azure-Conv`** | 0.035 req/s | 0.108 | 0.136 | **0.138 req/s** | **3.90× / 1.28×** | `261.5 → 60.4 ms` (**4.33×**) | **0.0%** |
| **Qwen2.5-7B (`DDR5-4ch`) `Azure-Code`** | 0.009 req/s | 0.012 | 0.022 | **0.023 req/s** | **2.50× / 1.92×** | `261.3 → 60.3 ms` (**4.33×**) | **0.0%** |
| **Mixtral-8x7B (`DDR5-8ch`) `Azure-Conv`** | 0.009 req/s | 0.057 | 0.071 | **0.080 req/s** | **8.92× / 1.41×** | `428.5 → 171.0 ms` (**2.51×**，+13% vs Static 4+4) | **0.0%** |

- **内存子系统与 PIM 粒度敏感性**：
  - `DDR4-4ch`：`CPU-Only` 在 `120 ms` TPOT SLO 下达标率为 `0%`，`ACE-Compiler` 解锁 **`0.107 req/s`**（相对 `Serial` **`1.33×`**，p95 TPOT `97.2 ms`）；`DDR5-8ch`（32 核）达 **`0.372 req/s`**（p95 TPOT **`30.3 ms`**）。
  - 商用级 **Rank-PIM (`4×`)** 在 `ACE-Compiler` 异构重叠下已捕获侵入式 **AllBank-PIM (`16×`)** 约 **`99.0%`** 的 SLO 达标率（`66.3%` vs `67.0%`），显著降低硬件落地门槛。
- **诚实退化与显式回退边界相图（`Qwen2.5-7B`, `DDR5-4ch`）**：
  - 短上下文大批量 **`(S=128, B=128)`**：混合批 `CPU-Only`（`671.9 ms`）略优于隔离 PIM（`676.7 ms`），编译器精确识别并触发 **`fallback_cpu`** 杜绝负优化；
  - 长上下文大批量 **`(S=16384, B=128)`**：`Static 2+2` 严重退化至 `1305.4 ms`（劣于 `CPU-Only` 与 `Serial`），`Shared-DDR` 违反 JEDEC 刷新规范，而 `ACE-Compiler` 自适应切换至 **`iso_1+3_pp`** 达 **`870.2 ms`**（相对 `CPU-Only` **`1.37×`**、`Serial` **`1.27×`**、`Static 2+2` **`1.50×`**）。

---

### 3.5 Exp 5：CPU/NPU + DDR/LPDDR-PIM 三引擎异构并行全栈扩展（18 组 gem5 O3 + 220 组 Azure Trace）

在不破坏现有 Exp 1–4 x86 ACE 基线的前提下，向后兼容扩展了 **MLIR 多后端中端（`ace.npu_gemm`、`ace.dma_barrier`、`ace.hetero_device_plan`）**、**C11 三引擎异步 DAG 运行时（`ace_npu_doorbell.c`、`ace_async_dag.c`）** 与 **gem5 Patch 0009（`AceNpuAccelerator` 真实 `DmaDevice`）**，通过 MLIR FileCheck、Intel SDE Gate 1D（`h0 = -0.0200` 位一致）与 18 组周期精确 gem5 O3 实测及 17,319 请求 Azure Trace 跨平台验证，详见 [EXP5_NPU_PIM_REPORT.md](file:///c:/Users/rvgsc/OneDrive/大学/课题组/ACE-Compiler/experiments/exp5_npu_pim/results/EXP5_NPU_PIM_REPORT.md)：

- **实证一（AI PC / 统一内存集成 NPU + `LPDDR5X-6400 8ch` 18 组 gem5 O3）**：
  - NPU 加速 Prefill GEMM 后，Prefill 转向 **DMA 带宽受限**，非隔离 `shared` 引发 `487` 次行冲突并将 CPU AVX10.2 拖慢 **`5.08×`**（`5.46 → 27.71 ms`）；直接跨池 KV DMA 写回触发 `28` 次冲突；
  - 静态 `4+4` 在 `B=32` 退化至 **`0.86×`**（Qwen）与 **`0.88×`**（Mixtral），极限 `1+7` 令 NPU DMA 饥饿至 `0.85×`，而 **`ACE-Compiler` 自适应 `2+6` Ping-Pong + 2-微块三引擎异步 DAG** 在 `Qwen2.5-7B` 取得 **`1.29×`**（较 `4+4` **`1.50×`**，`88.0%` 均衡）、在 **Mixtral-8x7B MoE** 取得 **`1.32×`**（较 `4+4` **`1.50×`**、**`98.0%`** NPU/PIM 均衡，CPU AVX10.2 100% 隐藏且 `RowConf=0, HostBlk=0`）；轻载 `B=16` 下则自动切回 `4+4` 获 **`1.23×`**。
- **实证二（服务器 `DDR5-4ch` 集成 NPU vs 独立 PCIe Gen5 / CXL 3.0 NPU）**：
  - 集成 NPU `shared` 冲突达 `396 / 2,199`（CPU 拖慢 `5.9×`），静态 `2+2` 退化至 `0.90×`，自适应 `1+3` 获 **`1.11×`**（较 `2+2` `1.24×`，`0/0` 冲突）；
  - 独立 **PCIe Gen5 / CXL 3.0 NPU** 借私有显存消除主机权重流，将 `3ch` 主机 DDR5 全部释放给 PIM Decode，取得 **`1.34×`**（`29.5 ms`、`0.0 us` DMA 停顿、显式 `9.3 us` 互联 KV 传输、`0/0` 冲突）。
- **实证三（17,319 官方 Azure 留出请求跨平台对比与互联/回退相图）**：
  - `Azure-Conv / Code` 上，集成 NPU + `LPDDR5X-8ch` 达 `0.274 / 0.061 req/s`（较串行 **`1.87× / 3.52×`**，修复 `NPU-Only 0% SLO`），集成 NPU + `DDR5-4ch` 达 `0.377 / 0.084 req/s`（较 `Host-Only` **`1.87× / 3.39×`**），独立 CXL 3.0 NPU 达 `0.839 / 0.173 req/s`（p95 TPOT **`35.1–38.7 ms`**）；
  - 互联带宽扫描覆盖 `PCIe Gen4 (16 GB/s) → CXL 3.1 (128 GB/s)`；全相图 12 个 `(S, B)` 工况无一负优化（全部 $\ge 1.00\times$），精确揭示高算力集成 NPU 在 `S<=2048, B>=64` 自动触发 **`fallback_npu`**、而在长上下文 `S=16384` 自动切换至 `iso_4+4` / `iso_2+6` / `iso_1+7`。

---

## 4. 凝练论文核心创新点（面向 ACM TACO / ESWEEK 投稿）

1. **首个端到端 x86 ACE v1.15 + DDR DIMM-PIM 双支柱 MLIR/LLVM 编译器与周期精确协同仿真基础设施**：补全 8 个开源可复现 `gem5 v26.0` O3 补丁，实现从 HuggingFace 模型配置到 Intel SDE / gem5 O3 位精确验证的全链路闭环。
2. **面向 ACE Palette 2 的硬件感知代码生成与尾声融合体系（支柱一）**：结合 `TILEMOVCOL` 硬件转置打包、防冲突填充、距离感知软件流水预取、`TCVTROWPS2BF16L/H+VORPS` 零重排 PIM KV 直写及 AVX10.2 非矩阵向量化，将单核 Prefill GEMM 提速 `2.37×–2.63×`、通用算子融合提速 `1.63×–1.99×`、非矩阵算子提速 `5.61×`（压降至 `5.0%–5.9%`）。
3. **揭示并根治共享 DDR 异构并行的两大微架构陷阱（支柱二）**：实证发现 **JEDEC DDR5 `tREFI` 刷新饥饿崩溃**与**跨池脏 KV 回写反压异常**，提出 **物理互补通道隔离 + 自适应非对称切分（`2+2`/`1+3`/`2+6`）+ Zero-Copy Ping-Pong / L2 视界门控 Epoch-Staged KV 发布**，将双支柱协同推向 `+51.3%–57.7%` 超加性收益，代价模型 MAPE 仅 **`0.77%`**。
4. **真实未缩水稠密/MoE 模型与万级官方生产 Trace 的全面验证与边界刻画**：覆盖 `Qwen2.5-7B` 与 `Mixtral-8x7B`（MoE）、DDR4/DDR5/8ch 与 Rank/BankGroup/AllBank PIM 敏感性，在 17,319 条官方 Azure 请求上实现 `2.50×–8.92×`（vs CPU）/`1.28×–1.92×`（vs Serial）JEDEC 安全峰值 SLO Goodput 与 `4.33×` p95 TPOT 压降，并给出清晰的显式 `fallback_cpu` 边界相图。

---

## 5. 关键文档与成果索引

| 类别 | 文件路径 | 核心内容 |
| :--- | :--- | :--- |
| **研究方案与排期** | `docs/RESEARCH_PLAN.md` | 研究动机、RQ1–RQ4、双支柱设计与 Exp 1–4 里程碑 |
| **Exp 1 报告** | `experiments/exp1_pillar1_codegen/results/PILLAR1_ABLATION_REPORT.md` | ACE 打包、融合、调度 3 大套件 DDR5/DDR4 消融 |
| **Exp 2 报告** | `experiments/exp2_pipeline_modes/results/EXP2_PIPELINE_MODES_REPORT.md` | 46 组 Mode A/B/C 横向对比、跨池回写反压与自适应 `1+3` |
| **Exp 3 报告** | `experiments/exp3_compiler_ablation/results/EXP3_ABLATION_REPORT.md` | 24 组 2×2 编译器消融、超加性协同与 `0.77%` MAPE 残差审计 |
| **Exp 4 全图剖析** | `experiments/exp4_full_graph/results/FULL_GRAPH_BREAKDOWN_REPORT.md` | 未缩水 Qwen2.5-7B 12 阶段剖析、AVX10.2 `5.61×` 与 DDR5 `tREFI` |
| **Exp 4 终版报告** | `experiments/exp4_full_graph/results/EXP4_TRACE_MOE_SENSITIVITY_REPORT.md` | Mixtral MoE / DDR4 10 组实测、17,319 Azure Trace 与敏感性/相图 |
| **Exp 5 终版报告** | `experiments/exp5_npu_pim/results/EXP5_NPU_PIM_REPORT.md` | CPU/NPU + DDR/LPDDR-PIM 18 组 gem5 O3、220 组跨平台 Trace 与 PCIe/CXL 敏感性 |
| **核心设计图集 (5 张 SVG)** | `docs/figures/fig1..fig5.svg` | 出版级矢量架构与机制图：研究总览、双支柱编译栈、通道隔离与 Ping-Pong KV、三引擎异步 DAG、闭式决策与回退相图 |
| **gem5 补丁集** | `third_party/gem5-patches/README.md` | `0001–0009` 完整 ACE v1.15 + DDR/LPDDR-PIM + AVX10.2 + `AceNpuAccelerator` 补丁文档 |

### 5.1 核心研究思想与架构设计图目录（`docs/figures/`）

| 编号 | 矢量文件 | 凝练主题与论文定位 |
| :--- | :--- | :--- |
| **图 1** | `docs/figures/fig1_research_overview.svg` | **研究总体思想（Overview）**：LLM 两阶段割裂与三大微架构陷阱 → 双支柱超加性协同（`+51.3%~+57.7%`）→ Exp 1–5 全栈实证闭环 |
| **图 2** | `docs/figures/fig2_dual_pillar_compiler.svg` | **双支柱多后端编译栈（Architecture）**：LLVM/LIBXSMM 混合 AOT 前端 → MLIR `ace-opt`（Pass 1–5 + A/B/C 三路径）→ LLVM 24 + C11 运行时 → gem5 Patch 0001–0009 |
| **图 3** | `docs/figures/fig3_memory_isolation_kv_handoff.svg` | **通道隔离与 Ping-Pong KV（Mechanism I）**：共享通道冲突/JEDEC `tREFI` 崩溃对照 vs 2 次幂互补物理通道隔离（`0` 冲突）+ KV 交接三代演进（`3.4 ms → 124.9 us → 0.17 us`，`734×`） |
| **图 4** | `docs/figures/fig4_three_engine_async_dag.svg` | **三引擎异步 DAG 与互联对比（Mechanism II）**：2-微块因果合法 `CPU (AVX10.2) || NPU/ACE || PIM` 泳道（非矩阵 `5.61×` 全隐藏）、LPDDR5X-8ch 延迟分解（MoE `98.0%` 均衡）及集成 vs PCIe5/CXL 3.0 对比 |
| **图 5** | `docs/figures/fig5_regime_phase_decision_map.svg` | **闭式决策流与诚实回退相图（Decision & Scope）**：四级代价模型决策流（`MAPE 0.77%` / `ε=0.02` / Mode B 剪枝）+ `x86 ACE DDR5` 与 `Integrated NPU LPDDR5X` 两张 `(S_dec × B_dec)` 零负收益实测相图 |

---

## 6. 面向 2027 年上半年投稿的后续计划

1. **论文全套矢量主图绘制（下一步立即可开展）**：基于已归档的 Exp 1–4 CSV/JSON，用 Python `matplotlib` 批量生成 6–8 张 ACM TACO / IEEE 出版级 PDF/SVG 矢量图（Pillar 1 消融柱线图、Mode A/B/C 与自适应 `1+3` 对比、2×2 超加性协同与 MAPE 残差图、Qwen2.5-7B 12 阶段堆叠前后对比、17,319 Azure Trace Goodput–TPOT 曲线、DDR/PIM 敏感性与 `(S, B)` 边界热力相图）。
2. **论文撰写与内部审校**：2027 年 1–3 月完成初稿（若赶 **ESWEEK 2027 Journal Track**，3 月底前可先投一版直通 IEEE TCAD / ACM TECS；主线按 **ACM TACO** 规范于 2027 年 5 月底前完成投稿）。
3. **可复现 Artifact 打包**：整理一键复现脚本（`scripts/`）与校验和，同步支撑 ACM Artifact Evaluation（Available / Functional / Reusable）徽章申请。
