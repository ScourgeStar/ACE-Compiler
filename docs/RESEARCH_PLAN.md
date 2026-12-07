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
- **RQ2（最优流水线并行模式）**：面向不同 Prompt 长度、请求批大小与到达率，哪种异构流水线并行模式（跨请求块级流水、子批层级交错流水、单 Prompt 分块与在线 KV 布局递交流水）在因果依赖合法前提下实现最优的延迟/吞吐折中？
- **RQ3（AMX 启发式编译协同增益）**：借鉴 Intel AMX 编译器与异构 PIM 编译框架思想，从 MLIR/LLVM ACE 编译后端自动提取**访存轮廓（Memory Access Profile）**、在 `TILEMOVROW` 向量尾声直接生成 **DDR DIMM-PIM 均衡布局 KV**、并向运行时暴露 **KV 发布点与可抢占切分边界**，相比仅观测队列状态的无提示调度，能否显著降低共享 DDR 冲突并提升双阶段 SLO（TTFT/TPOT）下的有效吞吐率？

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

```mermaid
flowchart LR
    subgraph Compiler["ACE-Compiler (MLIR / LLVM 24)"]
        IR["LLM Graph (linalg)"] --> Part["Cost-Model Partitioner<br/>(ACE Prefill vs DDR DIMM-PIM Decode)"]
        Part --> ACEPath["ACE Prefill Backend<br/>4x2 Tile Blocking + KV-Layout Epilogue Fusion"]
        Part --> PIMPath["DDR DIMM-PIM Backend<br/>GEMV Command Descriptors + Bank Placement"]
        Part --> Prof["Access Profile Emitter<br/>(Bytes, Page Ranges, KV Publish & Preemption Points)"]
    end
    subgraph Runtime["Heterogeneous Pipeline Scheduler (Modes A / B / C)"]
        Sched["Latency-Aware Scheduler<br/>(Physical Channel/Rank/Bank Map + Queue State)"]
        Prof --> Sched
        ACEPath --> CPU["x86 O3 + ACE Matrix Engine<br/>(Prefill GEMM)"]
        PIMPath --> PIM["DDR DIMM-PIM Units<br/>(Decode GEMV)"]
        CPU -- "KV Publish (Fused PIM Layout)" --> DDR["Shared DDR4/DDR5 Channels<br/>& Memory Controller"]
        PIM <--> DDR
        Sched --> CPU
        Sched --> PIM
    end
```

---

## 4. AMX 启发式编译器架构设计（MLIR + LLVM 24）

遵循导师“参考 AMX 相关论文思路”的建议，吸收 **Intel AMX MLIR/LLVM 代码生成**、**HiNa-MoE**（读写融合布局转换）、**KTransformers / SparAMX / InfAMAX**（按形状与访存压力选核限流）、**Cinm (ASPLOS'24)**（MLIR 异构 CIM/CNM 分层编译）与 **ComPASS (MICRO'25) / PIMnast (SC24-W)**（DDR 兼容 PIM 协议与 bank 均衡布局）的核心方法，在 `ACE-Compiler` 中实现四层编译流程：

1. **`ACEPrefillTileBlocking`（AMX/ACE 多 Tile 寄存器分块与配置外提）**
   - 借鉴 AMX 论文将 `LDTILECFG`/`TILERELEASE` 提升至最外层循环外，避免热循环状态重配开销。
   - 针对 ACE Palette 2 的 8 个 Tile 寄存器（`T0..T7`）与 512-bit ZMM 供数特性，按有效行数 $M$ 自动选择 `4×2`（`64×32` 输出块，仅 `0.75` ZMM 加载/外积）、`2×4` 或 `1×4` 分块核，并通过 8 条独立累加链隐藏 `TOP2BF16PS` 8 周期流水延迟。
2. **`ACEKVLayoutEpilogueFusion`（面向 DDR DIMM-PIM 的 KV 尾声布局融合）**
   - 借鉴 **HiNa-MoE** 将布局重排并入存储尾声的思想，在 Prefill K/V 投影的 `TILEMOVROW` / `TCVTROWPS2BF16` 向量尾声中，直接将数据按 **PIMnast** 的多 Channel / Rank / Bank-Group 均衡格式写出，避免共享 DDR 内产生 $2 Q_{KV}$ 字节的额外搬运与重排。
   - 与“标准行主序写出 + 独立重排内核”形成严格消融对照。
3. **`ACEDDRPIMPartition`（基于代价模型的算子划分与模式选择）**
   - 编译期结合有效 $M$、上下文长度 $S$ 与模型层形参，生成 CPU ACE 与 DDR DIMM-PIM 双路径候选代码（GEMM 走 `@llvm.x86.acev1.*`，GEMV 走 `ace_ddr_pim_gemv_desc_t` 描述符）。
4. **`ACEAccessProfileEmission`（访存轮廓与 KV 发布点导出）**
   - 为每个候选 Prefill chunk 静态导出 `ace_chunk_profile_t`（计算量、预计执行周期、读写字节、逻辑张量页偏移、KV 发布边界与可切分点）。
   - 运行时将其映射至真实物理 DDR Channel / Rank / Bank-Group，并结合内存控制器队列状态与 TTFT/TPOT 剩余预算做出准入、切块或 CPU 回退决策。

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
| **Exp 1：单侧与双侧最小核校准** | Qwen2.5-7B 真实 QKV / FFN / 单层 GQA 形状，扫 $M \in \{1,4,16,32,64\}$、$S \in \{128,1024,4096,16384\}$。在 `13950hx` 上用 LLVM 24 + Intel SDE + gem5 O3（DDR4/DDR5）实测稠密 ACE Prefill 核，并对标 LIBXSMM 2.0 / oneDNN 3.14；同步校准 DDR DIMM-PIM Decode GEMV 与同/异 Rank/Bank 共享 DDR 干扰。 | 数值精度、ROI 周期、Tile 利用率、DDR 读写字节、行缓冲命中率、命令/数据总线占用。 |
| **Exp 2：候选流水线模式 A/B/C 横向对比** | 在相同 DDR DIMM 硬件预算、相同模型精度与相同请求流下，对比 **Mode A（跨请求）**、**Mode B（子批交错）**、**Mode C（单 Prompt 分块交接）** 以及串行异构、优化 CPU-only（Chunked Prefill + Continuous Batching）、理想独立资源上界。 | 端到端延迟、TTFT、TPOT/ITL、双引擎利用率（ACE vs PIM）、不同 $(S, B, \lambda)$ 下的最优模式相图。 |
| **Exp 3：编译器机制四组消融** | 在最优流水线模式下，交叉验证 `[常规 KV + 重排 vs ACE 尾声融合写 PIM 布局]` × `[无提示队列调度 vs 编译器访存轮廓引导调度]` 四组消融。 | Bank/Rank 冲突率、队列等待、KV 交接延迟、预测残差覆盖率、尾延迟（p95/p99）。 |
| **Exp 4：7B 稠密全图 + 规模化 Trace + MoE 泛化** | 跑通 Qwen2.5-7B 全图功能核验与 Azure LLM Inference Trace 开放式回放（计划 $\ge 10{,}000$ 请求，校准窗与测试窗分离），并补充 Mixtral-8x7B MoE 泛化与 DDR4/DDR5/通道数敏感性分析。 | SLO Goodput（达标请求/s）、tokens/s、回退率、CPU-only 占优与并发退化边界。 |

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
