# 面向 x86 ACE 与 DDR DIMM-PIM 异构并行 LLM 推理的编译优化与协同流水线研究方案

> **实验主机**：`ssh 13950hx`（`~/workspace/gem5`、`~/workspace/ACE-Compiler`）  
> **代码仓库**：`https://github.com/ScourgeStar/ACE-Compiler.git`  
> **主平台形态**：x86 CPU（内置 ACE 矩阵引擎）+ **DDR DIMM 级 PIM**（共享主机 DDR 通道与控制器）  
> **投稿目标**：CCF 体系结构/微架构类期刊（截稿不晚于 **2027 年 6 月**，内部冻结 **2027 年 5 月 31 日**）  
> - **主冲**：**ACM TACO**（CCF-A，全年滚动投稿，初审 6–8 周，最贴合编译器+体系结构双核心）  
> - **双通道机会**：**ESWEEK 2027 Journal Track**（预计 2027 年 3 月底截稿，直通 **IEEE TCAD [CCF-A]** / **ACM TECS [CCF-B]**）  
> - **备选顶刊/高级期刊**：**IEEE TC**（CCF-A）、**IEEE TPDS**（CCF-A）、**JSA**（CCF-B）

---

## 1. 研究动机与核心问题

大语言模型（LLM）推理在计算与访存特性上存在天然的两阶段割裂：

1. **Prefill 阶段（Compute-Bound，GEMM 主导）**：提示词多 token 并行投影与计算，算术强度高。x86 新一代标准矩阵扩展 **ACE v1.15**（AMD/Intel x86 EAG 联合发布）将 2D 外积引擎与 AVX10 512-bit `ZMM` 向量寄存器深度耦合，利用 `4×2` 阻塞寄存器核（占用全部 8 个 Tile 寄存器 `T0..T7`）可将每次外积的向量加载量从 `2.0` 降至 `0.75`，非常适合执行高复用 Prefill GEMM。
2. **Decode 阶段（Memory-Bound，GEMV 主导）**：自回归逐 token 生成权重复用率极低。前期在 `gem5` O3 上的实测表明：单 token Decode 下 ACE `16×16` Tile 的有效输出行仅占 `1/16`（**6.25%**），单机 DDR 带宽成为绝对瓶颈，纯 CPU 侧软件预取在带宽饱和下收益不足 1%。
3. **异构协同机会**：参照脉动阵列/矩阵引擎（Prefill GEMM）与内存内计算（Decode GEMV）的异构分工范式，将 Prefill 留在 CPU 内置的 ACE 矩阵引擎执行，而将 Decode 的低复用 GEMV（长上下文 KV-Cache Attention 与低批投影）由 CPU 下放给 **DDR DIMM 级 PIM**（Rank / Bank-Group 级存内计算单元）执行，并通过流水线实现 **“已完成 Prefill 的块递交存内 Decode + 下一阶段 Prefill 并行执行”** 的异构重叠。

**核心研究问题（Research Questions）**：
- **RQ1（分工边界）**：在共享 DDR DIMM 通道、控制器与命令/数据总线的约束下，CPU ACE 与 DDR DIMM-PIM 的精确盈亏边界如何由有效 token 批大小 $M$、上下文长度 $S$、KV 布局交接开销与 bank/总线竞争决定？
- **RQ2（ACE 专属编译融合与指令级调度）**：面向 x86 ACE v1.15 Palette 2（8 个 2D 累加 Tile + ZMM 直接供数、无 `TILELOADD/TILESTORED`）的微架构特性，从高级语言/MLIR 映射到 x86-64 汇编时，如何结合 **ACE 专属算子融合替代**（如 `TCVTROWPS2BF16L/H+VORPS`、寄存器内 Linear+Bias/Residual/Activation 融合与 AVX10 向量化按需打包）以及 **显式指令顺序重排与软件流水线**（双缓冲 ZMM 交错、距离感知预取、Cache-Set 避冲突填充与蛇形遍历），最大化单核流水线发射效率（IPC）与 L1/L2 Cache 命中率？
- **RQ3（最优流水线并行模式）**：面向不同 Prompt 长度、请求批大小与到达率，哪种异构流水线并行模式（跨请求块级流水、子批层级交错流水、单 Prompt 分块与在线 KV 布局递交流水）在因果依赖合法前提下实现最优的延迟/吞吐折中？
- **RQ4（AMX 启发式异构编译协同增益）**：借鉴 Intel AMX 编译器与异构 PIM 编译框架思想，从 MLIR/LLVM ACE 编译后端自动提取**访存轮廓（Memory Access Profile）**、分配互补物理 DDR 通道掩码、在 `TCVTROWPS2BF16`/`TILEMOVROW` 向量尾声直接生成 **DDR DIMM-PIM 均衡布局 KV**、并向运行时暴露 **KV 发布点与可抢占切分边界**，相比仅观测队列状态的无提示调度，能否显著降低共享 DDR 冲突并提升双阶段 SLO（TTFT/TPOT）下的有效吞吐率？

---

## 2. 系统架构与 DDR DIMM-PIM 硬件模型

### 2.1 目标平台配置（匹配 DDR 服务器环境）
主实验采用**单插槽 x86 处理器（含 ACE v1.15 外积矩阵引擎）+ 多通道 DDR4/DDR5 DIMM-PIM** 系统模型（LPDDR 芯片级 PIM 仅作论文讨论/敏感性分析对照，不作为主仿真平台）：

- **主机 CPU（gem5 O3 精确建模）**：x86-64 O3 核心 + AVX10.2 512-bit ZMM + ACE v1.15 Palette 2（8 个 `16×16×32b` 累加 Tile 寄存器，无 `TILELOADD/TILESTORED`，所有输入经 ZMM 喂入 `TOP2BF16PS`/`TOP4BSSD`，输出经 `TILEMOVROW`/`TCVTROWPS2BF16` 回写向量寄存器）。
- **DDR DIMM-PIM 层次模型**：
  - 挂接在标准多通道 DDR4/DDR5 总线上的 DIMM 级存内计算模块（支持 **Rank 级 / Bank-Group 级 / All-Bank-in-DIMM** 三种粒度参数化扫描，对齐 AxDIMM、UPMEM、ComPASS、PIMnast、NeuPIMs 文献假设）。
  - 主机 CPU 与 DIMM-PIM **共享 DDR 内存控制器、物理地址空间、命令/地址总线与数据总线**。
  - **竞争与一致性建模**：基础配置为**同 Rank/Bank 互斥**，异 Channel / 异 Rank（或协议许可下的异 Bank-Group）允许主机访存与 PIM 命令交错；显式建模行缓冲冲突、读写总线切换（$t_{\text{RTW}}/t_{\text{WTR}}$）、刷新、PIM 不可抢占计算窗口，以及非一致内存域下的 Cache Writeback（`CLWB`）/ Invalidate 同步开销。
  - **独立通道 / 双行缓冲（Dual Row Buffer）**作为架构敏感性与性能上界对照。
- **数据精度**：CPU 侧主精度为 **BF16 输入 + FP32 累加**（`TOP2BF16PS`），并以 **INT8**（`TOP4BSSD`）验证通用性；DDR DIMM-PIM 侧显式标注算术格式（BF16/FP16/INT8）并保持同精度对照。

---

## 3. 候选异构流水线并行模式（实验驱动选优）

由于自回归 LLM 存在严格的因果依赖（**单个 Prompt 的第 1 个 Decode token 必须等待该 Prompt 最后一块完成全部 Transformer 层后才能生成**），任何非法跨越因果依赖的并行都会被评审直接否决。本项目将以下三种**严格满足因果数据依赖**的流水线模式统一纳入编译器与调度器参数空间，通过可控实验确认各自的最优适用区间：

| 候选模式 | 并行机制与数据流 | 适用工作负载假设 | 潜在瓶颈（需实测验证） |
| :--- | :--- | :--- | :--- |
| **Mode A：跨请求分块流水** *(Cross-Request Chunked-Prefill + PIM-Decode)* | 请求 A 完成 Prefill 并提交 PIM 布局 KV 后，在 DDR DIMM-PIM 执行 Decode GEMV；同时 CPU ACE 并行执行请求 B 的 Prefill Chunk GEMM。 | 多请求并发在线服务、混合长短 Prompt、连续批处理。 | 共享 DDR 通道/Rank 的命令与数据总线竞争；Prefill chunk 过大导致 Decode ITL 抖动。 |
| **Mode B：子批层级交错流水** *(Sub-Batch Layer-Interleaved，类 NeuPIMs)* | 将批内请求拆为 Sub-batch 1/2：Sub-batch 1 在 PIM 执行 Attention/低复用 GEMV 时，Sub-batch 2 在 ACE 执行线性层/FFN GEMM，按层交错。 | 中大批量推理、同批内包含大量 Ready Decode 与 Prefill/FC 算子。 | 层间同步栅栏频繁；当批大小足够大时，投影层回到 CPU 反而更优。 |
| **Mode C：单 Prompt 分块与在线 KV 递交流水** *(Single-Prompt Chunked-Prefill + Online KV-Layout Handoff)* | 超长单个 Prompt 切分为块 $C_0, C_1, \dots$；ACE 完成 $C_i$ 的 QKV/FFN 计算后，在 `TILEMOVROW` 尾声直接把 $C_i$ 的 KV 以 PIM 均衡布局写回并提交至 DDR DIMM，与下一块 $C_{i+1}$ 的计算/长前缀读密集 Attention 衔接，并在最终块结束后零重排切换至 PIM Decode。 | 单请求超长上下文（$S \ge 4096$）、低并发本地/边缘推理（TTFT 与首 token 交接敏感）。 | 单请求内真实计算重叠窗口小于多请求模式，主要收益来自消除 KV 二次重排与降低首 token 交接延迟。 |

### 3.1 Exp 2 实测锁定的最优流水线模式相图（46 组闭环 gem5 O3 验证）

基于真实 MLIR 编译的 `V4_full_fused` ACEv1 核（Qwen2.5-7B 2 层）+ 原生 `AcePimDoorbell` MMIO 异步派发 + 单仿真物理 DDR 通道隔离（`PartitionedChanneledMemory`），Exp 2 在 DDR5-4ch 与 DDR4-2ch 上完成 46 组对照实测（详见 `experiments/exp2_pipeline_modes/results/EXP2_PIPELINE_MODES_REPORT.md`），实证锁定以下编译决策相图与三项核心架构发现：

1. **核心发现 1 — 跨池脏 KV 回写反压异常与编译器 Epoch-Staged KV 发布机制**：
   - 即使物理上已将 Prefill 权重/激活严格限制在通道池 0（`Ch 0/1`，Pool 1 读流量 = `0 KiB`），若 `kv_proj` 在 Pool 1 正执行长上下文 PIM Decode 期间将新生成的 `128 KiB` KV 直接写入 Pool 1 地址空间，L2 脏行驱逐回写会撞上忙碌的 PIM Rank，引发 `2,170–5,306` 次主机写阻塞并将 Prefill 拖慢 `+840 us`（DDR5）至 `+1,008 us`（DDR4）。
   - **编译器修复（Epoch-Staged KV Publishing）**：在 PIM 活跃期间将融合后的 PIM 原生 KV 暂存至 Pool 0（`RowConf = 0, HostBlk = 0`），待 PIM 屏障返回、Pool 1 空闲后再统一发布（或零拷贝 Ping-Pong 通道角色轮换），使 DDR5 `B=4, S=16K` 加速比由 `1.24x` 跃升至 **`1.35x`**、DDR4 `B=2, S=16K` 由 `1.10x` 跃升至 **`1.33x`**。
2. **核心发现 2 — 模式优劣与非对称通道划分的必要性**：
   - **未隔离共享 DDR（`shared_ddr`）全面失效**：所有多请求工况均慢于串行异构（`0.96x–1.00x`，`384–499` 次行缓冲冲突）。
   - **Mode A 严格支配 Mode B**：`Mode B` 将 Prefill 切分为 `2×M=32`（`2×4` Tile），导致每层权重从 DDR 流式读取两倍且引入 `2L` 同步栅栏，在全部 DDR5/DDR4 工况下均落后于 `Mode A`（`0.80x–1.15x` vs `1.00x–1.38x`）。
   - **重度 PIM 负载下静态对称 `2ch+2ch` 崩溃，自适应非对称 `1ch+3ch` 胜出**：在 `B=8, S=16384` 时，静态 `2ch+2ch` 因 PIM 通道减半退化至 **`0.93x`**（慢于串行），而编译器自适应切换为 **`1ch` Prefill（`0x1`）+ `3ch` PIM（`0xE`）** 后取得 **`1.38x`**（较静态 `2+2` 提速 **`1.48x`**，且达侵入式 Dual-Row-Buffer 硬件上界 `1.88x` 的 73%；在 `B=2/4, 16K` 达硬件上界的 88%–98%）；相比纯 `CPU-Only ACE` 端到端提速 **`2.43x–4.76x`**。
3. **核心发现 3 — 单用户 Mode C 须采用动态全通道 + `TCVTROWPS2BF16` 零重排**：
   - 单用户长上下文（$B=1$，无并发异请求 Decode）若静态切分 `2+2` 通道，会使 Chunk 0 Prefill 与串行首 token Decode 带宽减半（`6706 us` vs `5722 us`）；因此单用户模式必须采用 **Mode C（`TCVTROWPS2BF16` 融合零重排 + 动态全 4 通道）**，较非融合静态隔离提速 **`1.22x`**（`S=16384`）。

| 工况区间 | 编译器锁定最优模式与通道策略 | DDR5-4ch / DDR4-2ch 实测增益 | 关键依据 |
| :--- | :--- | :--- | :--- |
| **单用户长上下文**（无并发 Decode，$B_{\text{dec}}=0$） | **`Mode C`**（`TCVTROWPS2BF16` 融合 + 动态全通道） | **`1.16x–1.22x`** vs 非融合静态隔离 | 消除 KV 二次重排（`-198~251 us` TTFT）且保留全通道首 token 带宽 |
| **极轻多请求**（$T_{\text{pim}}(C) \le \Delta T_{\text{ace}}(C \to C_{\text{pre}})$，如 `B=1, S<=1K`） | **`Serial-Hetero`**（回退全通道串行） | `1.00x`（规避通道折半负收益） | PIM 重叠窗口小于通道减半开销，编译器自动回退 |
| **中重多请求**（`B=2..4, S=4K..16K`） | **`Mode A` + 物理对称隔离（`2ch+2ch` / DDR4 `1ch+1ch`）+ Epoch-Staged KV** | **`1.06x–1.35x`** vs Serial（**`2.43x–4.76x`** vs CPU-Only） | `RowConf=0, HostBlk=0`，完全隐藏 Decode 延迟并消除跨池回写反压 |
| **极重长上下文多请求**（$T_{\text{pim}}(C/2) > \max(T_{\text{ace}}(1), T_{\text{pim}}(C-1))$，如 `B>=5, S=16K`） | **`Mode A` + 自适应非对称隔离（`1ch+3ch`）+ Epoch-Staged KV** | **`1.38x`** vs Serial（**`1.48x`** vs 静态 `2+2`） | 打破静态 `2+2` 退化（`0.93x`），按 $\arg\min_c \max(T_{\text{ace}}(c), T_{\text{pim}}(C-c))$ 平衡双引擎 |

### 3.2 Exp 3 编译器驱动 2×2 机制消融与代价模型残差审计（24 组闭环 gem5 O3 验证）

将上述决策律、主机内存控制器 2 次幂通道交错约束与 512 KiB L2 脏行驱逐视界门控（$T_{\text{pim}} > 900\text{ }\mu\text{s}$ 才启用 Epoch-Staged KV）正式落入 `ACEDDRPIMPartitionPass` / `ACEKVLayoutEpilogueFusionPass` / `ACEAccessProfileEmissionPass`（新增 `ace.schedule_plan` IR 与 C 运行时 ABI）后，基于**同一份 MLIR 源码**（`exp3_ablation_kernels.mlir`）仅通过切换 Pass 编译参数完成 6 大典型工况 × 4 组配置（`C0`/`C1`/`C2`/`C3`，共 24 组 SDE + gem5 O3 闭环验证，详见 `experiments/exp3_compiler_ablation/results/EXP3_ABLATION_REPORT.md`）：

- **双支柱强超加性协同（Super-Additive Synergy `+51.3%` 至 `+57.7%`）**：
  - 仅开 `TCVTROWPS2BF16` 融合（`C1`）在未隔离 `shared_ddr` 下受限于 `379–480` 次行缓冲冲突，仅获 **`1.03x–1.05x`**；
  - 仅开自适应通道隔离但保留非融合主机 KV 重排（`C2`），重排写流在长上下文 PIM 活跃期被忙碌的 Pool 1 阻塞 **`3,372–4,677 us`**，导致端到端反而退化至 **`0.76x–0.90x`**；
  - 双支柱协同全开（`C3`：融合 `TCVTROWPS2BF16` + L2 视界门控 Epoch-Staged KV + 自适应 `2+2`/`1+3`/`1+1` 通道隔离）将冲突清零（`RowConf=0, HostBlk=0`），取得 **`1.43x`**（DDR5 `B=4, 16K`）、**`1.46x`**（DDR5 `B=8, 16K`）与 **`1.37x`**（DDR4 `B=2, 16K`）综合加速，100-Epoch 混合流量下平均提速 **`1.28x`**、**p99 尾延迟降低 `-28.6%`**、**p95 Prefill TTFT 降低 `-35.6%`**。
- **编译器静态代价模型精度**：跨 DDR5-4ch 与 DDR4-2ch 多请求工况实测 **MAPE = `0.77%`**（最大残差 `1.76%` / `92.2 us`），策略与通道切分命中率 **`6/6 (100%)`**，残差安全裕度 $\epsilon = 1.8\%$ 覆盖率达 **100%**。

```mermaid
flowchart LR
    subgraph Compiler["ACE-Compiler (MLIR / LLVM 24 Dual-Pillar Stack)"]
        IR["LLM Graph (linalg)"] --> Part["ACEDDRPIMPartition<br/>(Roofline Split + Complementary DDR Channel Masks)"]
        Part --> Block["ACEPrefillTileBlocking<br/>(4x2/2x4/1x8 + L2 K-Block + AVX10 VecPack + Padding)"]
        Block --> Fuse["ACEEpilogueFusion<br/>(TCVTROWPS2BF16 KV-PIM & Bias/Act/Residual Fusion)"]
        Fuse --> SchedPass["ACEScheduleAndPrefetch<br/>(K-Unroll SWP + Load/TOP Interleave + Prefetch)"]
        Part --> PIMPath["DDR DIMM-PIM Backend<br/>(GEMV Command Descriptors + Bank Placement)"]
        SchedPass --> Prof["ACEAccessProfileEmission<br/>(L2-Aware Traffic, Channel Mask, Overlap Gate)"]
        PIMPath --> Prof
    end
    subgraph Runtime["Heterogeneous Pipeline Scheduler (Modes A / B / C)"]
        Sched["Latency-Aware Scheduler<br/>(Physical Channel/Rank/Bank Map + Queue State)"]
        Prof --> Sched
        SchedPass --> CPU["x86 O3 + ACE Matrix Engine<br/>(High-IPC / High-Cache-Hit Prefill)"]
        PIMPath --> PIM["DDR DIMM-PIM Units<br/>(Decode GEMV)"]
        CPU -- "Fused TCVTROWPS2BF16 KV Publish" --> DDR["Shared DDR4/DDR5 Channels<br/>& Memory Controller"]
        PIM <--> DDR
        Sched --> CPU
        Sched --> PIM
    end
```

---

## 4. 双支柱编译器架构设计（MLIR + LLVM 24）

遵循导师“参考 AMX 相关论文思路”的建议，吸收 **Intel AMX MLIR/LLVM 代码生成**、**TileFlow (SC'26)**（细粒度按需打包与物理放置对齐）、**HiNa-MoE**（读写融合布局转换）、**KTransformers / SparAMX / InfAMAX**（按形状与访存压力选核限流）、**Cinm (ASPLOS'24)**（MLIR 异构 CIM/CNM 分层编译）与 **ComPASS (MICRO'25) / PIMnast (SC24-W)**（DDR 兼容 PIM 协议与 bank 均衡布局）的核心方法，在 `ACE-Compiler` 中构建**双支柱、五层 Pass 编译流程**：

### 支柱一：面向 ACE 指令集特性的深度代码生成、专属算子融合与指令调度
1. **`ACEPrefillTileBlocking`（多 Tile 寄存器分块、L2 K-Blocking 与 AVX10 向量化按需打包）**
   - 借鉴 AMX 论文将 `LDTILECFG`/`TILERELEASE` 提升至最外层循环外，避免热循环状态重配开销与 Tile 寄存器溢出（0 spill）。
   - 针对 ACE Palette 2 的 8 个 Tile 寄存器（`T0..T7`）与 512-bit ZMM 供数特性，按有效行数 $M$ 自动选择 `4×2`（`64×32` 输出块，仅 `0.75` ZMM 加载/外积）、`2×4` 或 `1×8` 分块核，并结合 L2 驻留 K 维分块（`K_blk = 512/1024`）削减 DRAM 读流量。
   - 吸收 **TileFlow (SC'26)** 思想并针对 ACE 深度向量化：用 **AVX10 512-bit 向量打包微核**替代标量打包循环，在 L2 热区按需生成 VNNI-2 切片，同时对打包缓冲施加 **Cache-Set 避冲突填充（Anti-Aliasing Padding）** 与 **蛇形（Snake）Tile 遍历顺序**以提升 L1/L2 命中率。
2. **`ACEEpilogueFusion`（面向 ACE 专属指令集的算子融合替代，含 KV-PIM 与通用尾声融合）**
   - **KV-PIM 尾声融合**：在 Prefill K/V 投影尾声自动改写为 **`TCVTROWPS2BF16L/H + VORPS`**，直接在 ZMM 寄存器内完成 FP32→BF16 舍入与 VNNI-2 交错打包并按 **PIMnast** 多 Bank 均衡布局直写 DDR，彻底省去 FP32 写出与独立重排（消除 $2 Q_{KV}$ 搬运并实现“负 KV 开销”）。
   - **通用 Linear/FFN 尾声融合**：将 `MatMul + Bias + Residual Add + Activation (ReLU/SiLU) + BF16 输出` 直接融合进 `TILEMOVROW` / `TCVTROWPS2BF16` ZMM 寄存器尾声，用 ACE/AVX10 专属向量指令在寄存器驻留期原地完成逐元素融合与精度转换，避免中间激活写回 L2/DRAM；后续扩展至 Prefill Attention `Q×K^T → Online Softmax → P×V` 融合与 `TOP4BSSD`（INT8）量化尾声融合。
3. **`ACEScheduleAndPrefetch`（面向流水线效率与 Cache 命中率的指令顺序优化与软件流水线）**
   - **K 维展开与双缓冲软件流水线（Software Pipelining）**：将内层 K 规约循环按 2×/4× 展开并软件流水化，把下一拍 `kp+1` 的 `A`/`W` ZMM 加载与当前拍 `kp` 的 `TOP2BF16PS` 外积按端口配比交错发射，打破“批量 Load → 批量 Compute”的发射突发瓶颈。
   - **8-Tile 发射序与 ZMM 活跃期压缩**：针对 `TOP2BF16PS` 8 周期流水延迟与 2 周期发射间隔，重排 8 个独立 Tile 累加链的发射顺序（矩阵端口与加载端口交替均衡），压缩同时活跃的 ZMM 寄存器数量以消除 O3 ROB/RS 阻塞与 ZMM spill。
   - **距离感知软件预取（Distance-Aware Prefetching）**：按 K 迭代步长和 L1/L2 缺失延迟在计算缝隙插入 `PREFETCHT0`/`PREFETCHT1`（下一拍 `A`/`W` 缓存行与下一 `N`-panel 权重），并衔接 LLVM 后端目标调度策略，同步推高 IPC 与 L1D/L2 命中率。

### 支柱二：Prefill (ACE) + Decode (DDR DIMM-PIM) 异构异步流水线与协同调度
4. **`ACEDDRPIMPartition`（基于代价模型的算子划分与物理 DDR 通道隔离）**
   - 编译期结合 Exp 1 标定的 Roofline 盈亏边界与有效 $M$ / 上下文长度 $S$，自动将计算密集型 Prefill 映射至 `@llvm.x86.acev1.*`，将带宽受限型 Decode GEMV 下放为 `ace_ddr_pim_gemv_desc_t` 描述符。
   - 将 TileFlow 的物理放置对齐推广至共享 DDR 通道层，为并发 Prefill 与 Decode 阶段分配互补物理 DDR 通道掩码（如 DDR5-4ch 下的 `0x3` vs `0xC`），零硬件修改消除同通道/同 Rank 行缓冲冲突。
5. **`ACEAccessProfileEmission`（访存轮廓、通道掩码与重叠准入导出）**
   - 为每个候选 Prefill chunk 静态导出 `ace_chunk_profile_t`（计算量、K-blocking 后精确 L2 感知读写字节、互补 DDR 通道掩码、KV 发布边界与 Exp 1B 并发重叠准入标记）。
   - 运行时结合真实物理 Channel / Rank / Bank-Group 映射、内存控制器队列状态与 TTFT/TPOT 剩余预算做出异步准入、切块或 CPU 回退决策；且支柱一削减的 Prefill DRAM 流量直接降低通道隔离的带宽折半代价，放大支柱二的异构并行收益。

---

## 5. 理论代价模型与可证伪命题

### 5.1 计算–访存边界与算子卸载判据
对线性层 $Y = X W^\top$（$X \in \mathbb{R}^{M \times K}$，$W \in \mathbb{R}^{N \times K}$），计算量 $F = 2 M K N$ FLOP，理想算术强度为：
$$I = \frac{2 M K N}{b_w K N + b_x M K + b_y M N} \quad (\text{FLOP/B})$$
当 BF16 权重从 DRAM 流出且占主导时，$I \approx M$。CPU ACE 侧耗时估计为 $T_C = O_C + \max(F / P_C, Q_C / B_C)$；DDR DIMM-PIM 侧耗时由最忙 Rank/Bank-Group 内部执行时间叠加命令启动、输入广播、部分和归约、写回同步与队列等待构成（$R_P$）。仅当 $R_C - R_P > \epsilon$ 且满足双阶段延迟预算时卸载 PIM（$\epsilon$ 由校准集残差决定并在留出集冻结）。

### 5.2 KV 交接代价
单请求未压缩 KV 字节量为：
$$Q_{KV} = 2 L S H_{KV} d_h b$$
以 **Qwen2.5-7B**（$L=28, H_{KV}=4, d_h=128, b=2\text{ B}$）为例，逻辑大小为 `56 KiB/token`，4096 token 时达 **224 MiB/请求**。共享 DDR 内先写常规布局再重排至少搬运 $2 Q_{KV} = 448\text{ MiB}$；通过尾声融合直接写入 PIM 均衡布局可将搬运压缩至 $Q_{KV}$ 加上显式测量的写放大与 `CLWB`/一致性开销。

### 5.3 共享 DDR 并发收益边界
固定工作集、布局与算法，定义串行异构耗时 $T_{\text{serial}}$、独立资源理想重叠耗时 $T_{\text{ideal}}$ 与共享 DDR 实际耗时 $T_{\text{shared}}$。异构并行仅在**重叠空间大于共享竞争代价**时产生净收益：
$$T_{\text{serial}} - T_{\text{ideal}} > T_{\text{shared}} - T_{\text{ideal}}$$
在线准入采用残差裕度约束 $\widehat{R}_i + \widehat{\Delta}_i + \epsilon_i \le d_i$，并在实验中报告超时率、预测覆盖率以及显式回退（短上下文、热权重、大 $M$、PIM 队列饱和）边界。

---

## 6. 分阶段实验设计与主图规划

| 阶段 | 实验内容与交付 | 核心观测指标 |
| :--- | :--- | :--- |
| **Exp 1：单侧与双侧最小核校准 + ACE 编译优化消融** | Qwen2.5-7B 真实 QKV / FFN / 单层 GQA 形状，扫 $M \in \{1,4,16,32,64\}$、$S \in \{128,1024,4096,16384\}$。在 `13950hx` 上用 MLIR/LLVM 24 + Intel SDE + gem5 O3（DDR4/DDR5）实测稠密 ACE Prefill 核并对标 LIBXSMM 2.0 / oneDNN 3.14；同步完成 **ACE 编译深度优化消融**（标量打包 vs AVX10 向量打包+防冲突填充、突发发射 vs `ACEScheduleAndPrefetch` 软件流水重排+预取、独立算子 vs `ACEEpilogueFusion` 专属指令融合），以及 DDR DIMM-PIM Decode 与共享 DDR 通道隔离标定。 | 数值精度、ROI 周期、**IPC、L1D/L2 命中率**、Tile/ZMM 零溢出、DDR 读写字节、行缓冲命中率、命令/数据总线占用。 |
| **Exp 2：候选流水线模式 A/B/C 横向对比** | 在相同 DDR DIMM 硬件预算、相同模型精度与相同请求流下，对比 **Mode A（跨请求）**、**Mode B（子批交错）**、**Mode C（单 Prompt 分块交接）** 以及串行异构、优化 CPU-only（Chunked Prefill + Continuous Batching）、理想独立资源上界。 | 端到端延迟、TTFT、TPOT/ITL、双引擎利用率（ACE vs PIM）、不同 $(S, B, \lambda)$ 下的最优模式相图。 |
| **Exp 3：编译器机制四组消融** | 在最优流水线模式下，交叉验证 `[常规 KV + 重排 vs ACE 尾声融合写 PIM 布局]` × `[无提示队列调度 vs 编译器访存轮廓引导调度]` 四组消融。 | Bank/Rank 冲突率、队列等待、KV 交接延迟、预测残差覆盖率、尾延迟（p95/p99）。 |
| **Exp 4：7B 稠密全图 + 规模化 Trace + MoE 泛化（已完成）** | 全部三阶段已完成闭环实证：**Phase 1（框架搭建与未缩水全图基线）** 采用 LLVM/MLIR + LIBXSMM 混合范式（HF `config.json` → `emit_model_mlir.py` → AOT `libqwen25_7b_ace_kernels.a` / `libmixtral_8x7_ace_kernels.a` + 统一 C11 异构运行时 `libace_hetero_rt.a`），在 Intel SDE 验通 2 层 Prefill→Ping-Pong KV→2 步 Decode（Prefill 位精确 `max_abs_diff=0.000000`，Decode `rel_l2=1e-6`），并在 gem5 O3 完成 100% 原始尺寸 Qwen2.5-7B 全层 12 阶段剖析与 DDR5 `tREFI` 刷新饥饿安全边界揭示；**Phase 2A（定向 AVX10.2 全算子向量化）** 补齐 gem5 Patch 0008，将 5 项 Non-GEMM 算子提速 **`5.61x`**（占比由 `26.0%` 压降至 **`5.9%`**，全层 Prefill TTFT 提速 `1.27x`，动态指令减少 `111.9M`/层），使双引擎均衡度跃升至 **`89.7%`（2+2）与 `96.4%`（自适应 1+3）**，端到端全层加速达 **`1.67x`（纯异构 `1.41x`）与 `1.77x`（纯异构 `1.55x`）**；**Phase 2B（MoE 泛化、DDR4/DDR5/8ch/PIM 敏感性与 10K+ 官方 Azure Trace 回放）** 在 Intel SDE Gate 1C 与 gem5 O3 完成 10 组对称全尺寸实测——100% 未缩水 **Mixtral-8x7B MoE**（Top-2，50.47 GFLOP/层，`h0=-0.1400` 位一致，Non-GEMM 仅占 `5.0%`）在 `B=64` 取得 **`1.38x`** 纯异构加速与 **`83.9%`** 双引擎均衡（`RowConf=0/HostBlk=0`），**DDR4-2400 4ch** Qwen2.5-7B 在 `B=64` 取得 **`1.45x`** 与 **`95.7%`** 均衡（`2+2` 优于 `1+3` 的 `1.26x`）；并在 **17,319 条官方 Microsoft Azure 生产留出请求**（`Conv` 10,000 条 + `Code` 7,319 条，严格 Calibration/Holdout 隔离，冻结 $\epsilon=0.02$）上实证 Peak SLO Goodput 相对 `CPU-Only` / `Serial-Hetero` 分别达 **`3.90x / 1.28x`（Qwen-Conv，p95 TPOT 降 `4.33x` 至 `60.4 ms`）**、**`2.50x / 1.92x`（Qwen-Code）** 与 **`8.92x / 1.41x`（Mixtral DDR5-8ch，全部 JEDEC 安全方案最高）**，同时给出 DDR4/DDR5/8ch、Rank/BankGroup/AllBank-PIM 敏感性与显式 `(S=128, B=128)` `fallback_cpu` 退化边界相图。 | 全图数值精度、12 阶段剖析、MoE/DDR4 实测、17,319 请求 SLO Goodput、p95 TPOT、刷新安全性与退化边界相图。 |
| **Exp 5：CPU/NPU + DDR/LPDDR-PIM 三引擎并行全栈扩展（已完成）** | 向后兼容扩展 MLIR `ace` 方言（`ace.npu_gemm`、`ace.dma_barrier`、`ace.hetero_device_plan`）、C11 三引擎异步 DAG 运行时（`ace_npu_doorbell.c`、`ace_async_dag.c`）及 **gem5 Patch 0009**（`AceNpuAccelerator` 真实 `DmaDevice` + `LPDDR5_6400_1x16_BG_BL32` 8 通道模型），完成 MLIR FileCheck、Intel SDE Gate 1D、**18 组周期精确 gem5 O3 三引擎实测**与 **220 组 17,319 请求跨平台 Azure Trace 回放**：`LPDDR5X-8ch` 集成 NPU 上自适应 `2+6` Ping-Pong 打破静态 `4+4` 退化（`0.86x/0.88x`），在 `Qwen2.5-7B` 获 **`1.29x`**（较 `4+4` **`1.50x`**，`88.0%` 均衡）、在 `Mixtral-8x7B` MoE 获 **`1.32x`**（较 `4+4` **`1.50x`**、**`98.0%`** 均衡，CPU AVX10.2 100% 隐藏且 `RowConf=0/HostBlk=0`）；`DDR5-4ch` 独立 PCIe Gen5 / CXL 3.0 NPU + Host PIM 较集成串行提速 **`1.34x`**；17,319 请求 Trace 回放实证集成 NPU (`LPDDR5X-8ch`/`DDR5-4ch`) 较串行提速 **`1.87x–3.52x`**、CXL 3.0 NPU 达 `0.839 req/s`（`p95 TPOT 35.1–38.7 ms`），并给出无回归全相图（自动切换 `iso_4+4`/`iso_2+6`/`iso_1+7`/`fallback_npu`）。 | 三引擎并发重叠、NPU DMA 冲突/反压、LPDDR5X 窄通道自适应、PCIe/CXL 互联敏感性与 `fallback_npu` 相图。 |

---

## 7. 里程碑排期（面向 2027 年 5 月底投稿冻结）

| 时间 | 里程碑目标与验收标准 |
| :--- | :--- |
| **2026 年 12 月** | 完成旧方向归档与仓库重构；在 `13950hx` 上验通新稠密 `4×2` ACE Prefill BF16 核（SDE + gem5 O3 ROI）；构建 `build-mlir-acev1`；冻结 DDR DIMM-PIM 参数表与竞争仿真器选型（gem5 `MemCtrl`/`DRAMInterface` 扩展或 Ramulator2 联合校准）。 |
| **2027 年 1 月** | 完成 **Exp 1**（CPU ACE vs LIBXSMM/oneDNN 校准、DDR DIMM-PIM Decode 校准、同/异 Rank 共享 DDR 干扰实测），绘出第一张分工与并发盈亏边界图；完成 `ACEPrefillTileBlocking` 与 `ACEKVLayoutEpilogueFusion` 编译器原型。 |
| **2027 年 2 月** | 完成 **Exp 2**（流水线模式 A/B/C 系统对比实验），凭实测数据确定主推流水线架构与自适应切换规则；实现 `ACEAccessProfileEmission` 与运行时准入调度器。 |
| **2027 年 3 月** | 完成 **Exp 3**（四组编译器消融）与 Qwen2.5-7B 全图打通；**评估是否先抢投 ESWEEK 2027 Journal Track（预计 3 月底截稿，直通 IEEE TCAD / ACM TECS）**。 |
| **2027 年 4 月** | 完成 **Exp 4**（Azure 大规模 Trace 回放、MoE 泛化、DDR 通道/Rank/Bank-Group 敏感性分析），冻结全部实验脚本、随机种子与论文主图。 |
| **2027 年 5 月** | 按 **ACM TACO（CCF-A）** / **IEEE TC（CCF-A）** 规范完成论文撰写与内部审校，**5 月 31 日前提交**，6 月预留为补实验与审稿修改缓冲。 |
