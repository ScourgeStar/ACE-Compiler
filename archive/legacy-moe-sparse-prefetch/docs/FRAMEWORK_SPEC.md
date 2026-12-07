# ACE-Compiler：面向主流大语言模型推理的 x86 ACE 编译器—微架构协同优化研究与 Agent 实操框架规范

> **历史方案。** 本页保存早期 ACE 稀疏编译与缓存预取设计。当前项目以 CPU 矩阵引擎 Prefill、DRAM-PIM Decode 和共享内存协同为主线，现行研究目标、优先级和验收见 [CPU–DRAM-PIM 研究方案](RESEARCH_PLAN.md)。

> **版本**：v1.0（已对齐课题组导师创新建议、前期实验复盘与 `13950hx_Tailscale` 实测环境）  
> **目标截稿窗口**：不晚于 **2027 年 5 月 31 日**（适配 CCF 体系结构/微架构类顶会与期刊：**MICRO 2027**、**ASPLOS 2028**、**PACT 2027**、**IEEE TC**、**ACM TACO**）  
> **代码仓库**：`https://github.com/ScourgeStar/ACE-Compiler.git`  
> **远程实验环境**：`ssh 13950hx_Tailscale`（`~/workspace/ACE-Compiler` 与 `~/workspace/gem5` 的 `ace-v1-o3` 分支）

---

## 1. 研究背景、前期方向复盘与核心立意

### 1.1 x86 ACE v1.15 硬件执行模型的本质特征
与 Intel AMX（Palette 1）依赖 `16×16` 专用矩阵加载/存储指令（`TILELOADD` / `TILESTORED`，单次搬运 `1 KiB`）不同，**x86 AI Compute Extensions（ACE v1.15，Palette 2）完全移除了矩阵访存指令（执行即触发 `#UD`）**，采用**“向量馈送外积（Vector-Fed Outer Product）”**架构：
- **计算原语**：`TOP2BF16PS tmm_dst, zmm_a, zmm_b` 从两个 `512-bit` 向量寄存器 `ZMM`（各含 `32` 个 `BF16`，即 `16×2` 子块 = **`64 Bytes` = 恰好 1 条缓存行**）读取输入，在单指令内完成外积并累加至 `16×16` 的 `FP32` 矩阵寄存器 `TMM0..T7`（`opLat = 8` 周期，流水化发射间隔 `issueLat = 2` 周期）。
- **结果回写**：通过 `TILEMOVROW` 或 `TCVTROWPS2BF16[H,L]` 按行提取回 `ZMM` 向量寄存器，天然支持在寄存器内直接衔接 `RMSNorm`、`RoPE`、`SiLU ⊙ Up`（SwiGLU）、`Residual Add` 等向量尾声（Epilogue），实现**零 L1D 中间落盘的 Tile-ZMM 紧耦合算子融合**。

### 1.2 为什么前期研究方向受阻（关键实证诊断）
对服务器前期 40+ 组实验日志的复盘揭示了三个必须纠偏的核心问题：
1. **稀疏粒度错配**：前期脚本按 `16×16`（256 元素、`512B–1KB`）整块扫描 Mixtral/Llama 权重，自然块全零率为 `0 / 5,505,024`。然而 **ACE 的真实硬件原子粒度是单个 `ZMM` 馈送的 `16×2` 子块（`64 Bytes`）**！在 `16×2` 缓存行粒度下，无论是结构化块剪枝（Wanda / SparseGPT `16×2` 块稀疏，50%–75% 稀疏度无损精度）还是 MoE 路由/上下文激活稀疏，都与单条 `64B` 缓存行和单条 `VMOVDQA64` 指令形成 **1:1 硬件对齐**。
2. **纯稠密手工微内核已触及工业库天花板**：在稠密 BF16 算子上，`oneDNN v3.14`（`AVX10_2_ACE`）与 `LIBXSMM v2.0.0` 已具备成熟的 JIT 外积微内核；纯手工稠密调度加上软件 `PREFETCHT0` 仅在 Mixtral 全层带来 `0.146%–0.593%` 收益，不足以支撑 CCF 体系结构顶会论文。
3. **传统硬件预取在稀疏/MoE 下引发严重负优化**：前期 `gem5` O3 实验表明，开启默认 L2 `Stride` 预取器反而使 MoE 推理**变慢 `+8.96%`**，根源在于 `16` 个 L1D MSHR 被跨专家/非连续地址流迅速打满（MSHR Stall 周期从 `293M` 暴增至 `327M`）。

### 1.3 新研究方向的核心创新闭环（Compiler–Microarchitecture Co-Design）
紧扣课题总目标与导师建议，本项目构建 **“编译器前端融合 $\rightarrow$ 编译后端非零子块软件流水 $\rightarrow$ 微架构离散缓存预取（+ 可选 DRAM-PIM 扩展）”** 三层协同架构：
1. **创新点一（编译前端与中间表示层）**：设计面向 x86 ACE 的 **MLIR `ace` 方言与多级算子融合框架**（支持稠密 Transformer $\rightarrow$ 稀疏 MoE 平滑演进），结合动态 Token 分桶（`M`-Bucketing）将 `RMSNorm + QKV`、`Gate + Up + SwiGLU` 及动态路由专家映射至 `T0..T7` 寄存器生命周期内。
2. **创新点二（编译后端代码生成层）**：提出面向 `64B`（`16×2` BF16）结构化非零子块的 **`ACE-BSR` 存储格式与 4 级摆动模调度软件流水（`ACE-SMS`, Swing Modulo Software Pipelining）**，在跳过零子块的同时，重排非零索引解析、`ZMM` 双缓冲向量加载与跨 Tile 外积发射，彻底掩盖 `8` 周期 `TOP2BF16PS` 流水线延迟与间接寻址开销，消除内层稀疏分支预测失败。
3. **创新点三（微架构硬件协同层）**：在 `gem5` O3 缓存层次中设计编译器描述符驱动的 **微架构离散缓存预取器（`AceSGPrefetcher`, Scatter-Gather Cache Prefetcher）**，硬件异步遍历 `ACE-BSR` 的 `k_pair_idx` 与 MoE 路由 `token_idx`，并引入 **L1D MSHR 水位线自适应节流机制**（高水位时自动降级为 `PF_L2_ONLY`），根治 `Stride`/`IMP` 预取导致的 MSHR 饱和停顿。
4. **可选扩展模块（如有余力再开启）**：预留 **ACE-CPU + DRAM-PIM 异构卸载接口**（针对 Decode 阶段 `M < 8` 的冷专家纯访存受限 GEMV）。核心论文故事在 **纯 x86 ACE 编译器 + `AceSGPrefetcher`（M1–M4）** 下已构成严密自洽的 CCF-A/B 体系结构闭环。

---

## 2. 总体系统架构设计（方案 B：C++ MLIR 方言 + LLVM 24 ACEv1 后端）

```text
PyTorch / HuggingFace Safetensors (Llama-3 / Qwen2.5 / Mixtral-8x7B / Qwen3-MoE)
   │  [python/ace_compiler: FX Importer + 64B ACE-BSR Offline Weight Packer]
   ▼
MLIR High-Level Tensor Graph (linalg / tensor / arith / scf)
   │  Pass 1: ACELinalgFusionPass (RMSNorm+QKV, Gate+Up+SwiGLU, Residual Tile-ZMM Fusion)
   │  Pass 2: ACEBSRSparsifyAndPackPass (16x2 BF16 = 64B Cache-Line Sub-Block Representation)
   ▼
MLIR `ace` Dialect (!ace.tile<16x64xf32>, ace.top2bf16ps, ace.tilemovrow, ace.sg_prefetch_config)
   │  Pass 3: ACEMultiTileBlockingPass (Dynamic M-Bucketed T0..T7 Register Tiling: 1x8 / 2x4 / 4x2)
   │  Pass 4: ACESwingModuloPipeliningPass (ACE-SMS: 4-Stage Non-Zero Sub-Block Software Pipelining)
   │  Pass 5: ACESGPrefetchInsertionPass (Compute Lead Distance Delta & Emit 64B `ace_sg_desc_t`)
   │  [Pass 6 Optional: ACEOptionalPIMPartitionPass (Decode M < 8 Cold-Expert PIM Tagging)]
   ▼
MLIR LLVM Dialect ──► LLVM 24.0.0git IR (@llvm.x86.acev1.{tilezero,top2bf16ps,tilemovrowextract}.internal)
   │  [`llc -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2`]
   ▼
x86-64 + AVX10.2 + ACE v1.15 ELF Binary
   ├──► Gate 1: Intel SDE (`sde64 -future-ag`) Bit/Numerical Functional Verification
   └──► Gate 2: gem5 v26.0 (`ace-v1-o3` branch + `AceSGPrefetcher`) Cycle-Accurate O3 ROI Evaluation
```

---

## 3. 核心模块详细技术规范

### 3.1 `ACE-BSR`：64B 缓存行对齐的结构化非零子块格式
定义于 `include/ace/Runtime/ace_bsr.h` 与 `python/ace_compiler/bsr_packer.py`：
- 设权重矩阵 $W \in \mathbb{BF16}^{N \times K}$（$N$ 为 16 的倍数，$K$ 为 2 的倍数）。将其按输出通道每 `16` 行划分为 $N_{\text{blk}} = N / 16$ 个块行，按归约维每 `2` 列划分为 $K_{\text{pair}} = K / 2$ 个外积切片。
- 每个非零子块 $b \in [0, \text{nnzb})$ 存储 $16 \times 2 = 32$ 个 `BF16` 元素（按 VNNI 两两配对顺序排布），字节大小恒为：
  $$\text{Size}(b) = 16 \times 2 \times 2\text{ Bytes} = 64\text{ Bytes} = 1\text{ Cache Line} = 1\text{ ZMM Register}$$
- 索引结构采用两级压缩数组：
  - `uint32_t block_ptr[N_blk + 1]`：记录每个输出 `16` 列面板的非零子块起止偏移；
  - `uint16_t k_pair_idx[nnzb]`：记录第 $b$ 个非零权重子块对应的激活归约对下标 $k_p \in [0, K/2)$。因为单层 LLM 的 $K \le 32768$（$K/2 \le 16384 < 65535$），`uint16_t` 索引将元数据开销压低至 **每个 `64B` 数据块仅需 `2 Bytes`（3.125% 存储开销）**！

### 3.2 `ACE-SMS`：非零子块的四级摆动模软件流水（Swing Modulo Scheduling）
实现于 `lib/Transforms/ACESwingModuloPipelining.cpp`：
1. **硬件资源与依赖约束建模**：
   - 目标 O3 核心中：`MatrixOP`（`TOP2BF16PS`）延迟 $L_{\text{TOP}} = 8$ 周期，单单元发射间隔 $\text{II}_{\text{TOP}} = 2$ 周期。
   - 若对单个 `TMM` 连续发射外积，循环携带写后读依赖给出 $\text{RecMII} = 8$ 周期，算力利用率仅为 $2/8 = 25\%$。
   - **跨 Tile 交错（Multi-Tile Interleaving）**：利用 `ACEMultiTileBlockingPass` 同时维护 $C \in \{4, 8\}$ 个活跃累加器（如 `T0..T3` 对应 4 个输出块或 `2M×2N` 块；在融合 `SwiGLU` 中 `T0..T3` 算 `Gate`、`T4..T7` 算 `Up`，共享同一次激活 `ZMM` 加载！），使同一物理 `TMM` 的相邻更新间隔达到 $C \times 2 \ge 8$ 周期，将循环启动间隔压低至理论下界 $\text{MII} = \text{ResMII}$！
2. **四级软件流水阶段划分（Prologue $\rightarrow$ Steady Kernel $\rightarrow$ Epilogue）**：
   设当前输出面板组（或联合组）的非零迭代步为 $p = 0, \dots, P-1$：
   - **Stage 0（步 $p+3$，地址解算）**：读取 `kp = k_pair_idx[p+3]`（标量 GPR 预计算 `a_base + (kp << 6)`），消除 AGU 地址生成对向量 Load 的阻塞；
   - **Stage 1（步 $p+2$，协同预取窗口推进）**：当未启用硬件 `AceSGPrefetcher` 时作为软件预取对照基线发出稀疏 `PREFETCHT0`；当启用 `AceSGPrefetcher` 时零指令开销（由硬件流自动超前扫描）；
   - **Stage 2（步 $p+1$，ZMM 双缓冲加载）**：使用两组乒乓向量寄存器组（偶步 `zmm0..zmm4`，奇步 `zmm8..zmm12`）执行 `64B` 对齐向量加载 `VMOVDQA64`，避免寄存器写后读伪依赖并充分隐藏 L1D/L2 命中延迟；
   - **Stage 3（步 $p$，外积流水发射）**：对已就绪的缓冲寄存器组交错发射 `TOP2BF16PS`。
3. **分支消除与向量重排**：
   - 将稀疏跳过完全转化为紧凑的 `p_start .. p_end` 计数循环，内层 **零条件分支（Zero Inner-Loop Conditional Branch）**，彻底消除稀疏掩码导致的分支误预测惩罚。
   - 循环展开因子 $U \in \{2, 4\}$ 自适应匹配 ZMM 寄存器压力（不超过 24 个活跃 ZMM，严防栈溢出 Spill）。

### 3.3 `AceSGPrefetcher`：描述符驱动的微架构离散缓存预取器
实现于 `~/workspace/gem5`（`ace-v1-o3` 分支）的 `src/mem/cache/prefetch/ace_sg_prefetcher.{hh,cc}`，共享 ABI 头文件 `include/ace/Runtime/ace_sg_prefetch_abi.h`：
1. **软硬接口（64B 描述符 `ace_sg_desc_t`）**：
   - 编译器在进入 `ACE-BSR` 归约循环或 MoE 专家 Gather 循环前，通过 `ACESGPrefetchInsertionPass` 生成 `ace_sg_desc_t`（包含 `data_base_va`、`index_base_va`、`num_indices`、`elem_stride_bytes = 64`、`index_bytes = 2/4`、`lead_distance`、`l1d_mshr_watermark`）。
   - 在 Intel SDE 与普通物理机上，`ace_sg_prefetch_arm(&desc)` 退化为无副作用的合法指令；在 `gem5` 中，预取器捕获该配置并激活硬件 Stream Slot（共 4 个并发流槽位：分别服务稀疏激活、非零权重面板、MoE Gather 输入、下一专家头部预热）。
2. **前瞻距离公式（Compiler-Calculated Timeliness $\Delta$）**：
   $$\Delta = \left\lceil \frac{T_{\text{mem}}}{\text{II}_{\text{kernel}}} \right\rceil$$
   例如 $T_{\text{DRAM}} \approx 160$ 周期，单步 4-Tile 外积稳态耗时 $\text{II}_{\text{kernel}} = 8$ 周期，则编译器自动设定 $\Delta = 20$ 个非零子块，确保数据在 `Stage 2` 执行 `VMOVDQA64` 前恰好抵达缓存，既不迟到（Late Prefetch），也不过早冲刷活跃行（Early Eviction）。
3. **MSHR 水位线自适应节流状态机（解决前期 `+8.96%` 减速痛点）**：
   - 每次生成预取请求前，`AceSGPrefetcher` 查询 L1D 当前在途 MSHR 占用数 $M_{\text{used}}$（总容量 $M_{\text{max}} = 16$）：
     - 当 $M_{\text{used}} < \tau_{\text{low}}$（默认 `10`）：正常签发至 **L1D**；
     - 当 $\tau_{\text{low}} \le M_{\text{used}} < \tau_{\text{high}}$（`10..13`）：降级路由至 **L2 Cache Only**（在 `gem5` 中不占用 L1D MSHR，而由 L2 `32` 项 MSHR 吸收 DRAM 延迟，L1D Demand Miss 时仅需 ~12 周期从 L2 命中返回！）；
     - 当 $M_{\text{used}} \ge \tau_{\text{high}}$（`>= 14`）：暂停当前周期预取发射，100% 保障 O3 核心 Demand Load 的 MSHR 通道畅通。

### 3.4 稠密 Transformer 与稀疏 MoE 的算子融合及动态分桶策略
1. **稠密 Transformer 融合模式**：
   - `RMSNorm + Q/K/V Projection`：输入激活在 ZMM 中完成平方和归约与 `vrsqrt14ps` 缩放后，直接转化为 BF16 对馈送 `Q/K/V` 外积 Tile；
   - `Fused SwiGLU (Gate + Up)`：同一激活向量 `zmm_a` 同时馈送 `T0..T3`（Gate）与 `T4..T7`（Up），通过 `TILEMOVROW` 提取到 ZMM 后在寄存器内计算 $\text{SiLU}(g) \odot u$ 并原地转为 BF16 供 `Down_proj` 使用。
2. **稀疏 MoE 动态路由分桶（`include/ace/Runtime/ace_moe_bucket.h`）**：
   - MoE 各专家分配到的 Token 数 $M_e$ 动态变化。编译器预先生成 3 档免重编译分桶微内核：
     - $M_e \in [1, 16]$：`1M × 4N`（融合 Gate+Up 占满 `T0..T7`，有效行掩码处理尾部）；
     - $M_e \in [17, 32]$：`2M × 2N`（激活广播复用翻倍）；
     - $M_e \ge 33$：`4M × 2N` 计算密集型面板主循环 + 尾部回退。

### 3.5 可选扩展模块：DRAM-PIM 异构协同（`Milestone M5-PIM`，仅在进度充裕时开启）
- 仅针对 Decode 阶段 $M_e < 8$ 且算术强度 $< 2\text{ OP/Byte}$ 的冷专家（Cold Experts）：编译器通过 `ACEOptionalPIMPartitionPass` 将其标记为 `ace.pim_offload_region`，而将 Attention、共享专家（Shared Experts）与热专家保留在 ACE CPU 核上并行执行，通过 `gem5 + DRAMSim3/Ramulator2` 评估异构流水加速比。

---

## 4. 评测模型、数据类型与对比基线矩阵

### 4.1 评测模型与工作负载（Prefill + Decode 双阶段）
选用体系结构顶会最认可的开源主流架构，覆盖 **稠密 Transformer** 与 **粗/细粒度稀疏 MoE**：
1. **稠密 Transformer（含结构化块稀疏剪枝评估）**：
   - **Llama-3.2-1B / Llama-3.1-8B**（GQA + RoPE + SwiGLU 标准架构）
   - **Qwen2.5-7B**（不同维度比例验证）
   - 稀疏度设置：使用 Wanda / SparseGPT 生成 **0%（稠密）、50%、70%、80%** 的 `16×2`（`64B`）结构化块稀疏权重，同时评测 Contextual 激活稀疏场景。
2. **稀疏 MoE 架构**：
   - **Mixtral-8x7B**（8 专家 Top-2 路由，粗粒度大专家代表，$K=4096, N=14336$）
   - **Qwen3-30B-A3B**（或 Qwen2-57B-A14B，128 细粒度专家 Top-8 + Shared Expert，细粒度高离散访存代表，最能凸显 `AceSGPrefetcher` + `ACE-SMS` 优势！）
3. **输入规模扫描**：
   - **Prefill 阶段**：序列长度 $S \in \{128, 512, 2048\}$；
   - **Decode / Continuous Batching 阶段**：Batch Size $B \in \{1, 4, 8, 16, 32, 64\}$。

### 4.2 数据类型选择
- **主力精度**：**`BF16` 输入 + `FP32` Tile 累加**（`TOP2BF16PS` + `TCVTROWPS2BF16[H,L]` / `TILEMOVROW`）。这是研究流水线调度、寄存器阻塞与缓存预取最纯粹的黄金精度，避免被低比特反量化位操作干扰微架构结论。
- **泛化验证精度**：**`INT8`（W8A8，`TOP4BSSD`，`16×4 = 64B` 子块）**，用 1 组实验证明 `ACE-BSR` 与 `ACE-SMS` 对全部 `64B` 外积指令族的通用性。

### 4.3 对比基线与消融矩阵（Ablation & Sensitivity）
| 编号 | 对比系统 / 消融配置 | 说明与对比目的 |
| :--- | :--- | :--- |
| **B0** | `AVX-512 / AVX10.2 BF16` (`VDPBF16PS`) | 不使用 ACE Tile 的纯向量基线 |
| **B1** | `LIBXSMM v2.0.0` (ACE JIT) | 工业界高性能小矩阵 ACE JIT 基线（已部署于远程服务器） |
| **B2** | `oneDNN v3.14` (`AVX10_2_ACE`) | 工业界主流深度学习算子库 ACE 基线（已部署于远程服务器） |
| **O1** | `ACE-Compiler (Dense + Fusion)` | 本文编译器稠密算子融合 + 动态 `M` 分桶（对标并超越 B1/B2） |
| **O2** | `+ ACE-BSR` (`64B` 非零子块跳过，无 SMS) | 验证 `16×2` 缓存行块稀疏带来的计算与带宽缩减（暴露间接寻址与流水停顿） |
| **O3** | `+ ACE-SMS` (4 级摆动模软件流水，无硬件预取) | 验证编译后端软件流水掩盖 `TOP` 延迟与消除分支误预测的净收益 |
| **O4** | `O3 + gem5 Stride / IMP / FDP` | 对比传统微架构预取器（复现 Stride MSHR 饱和减速及通用间接预取器的局限） |
| **O5** | **`O3 + AceSGPrefetcher` (Full Co-Design)** | **本文完整编译—微架构协同方案（含 MSHR 水位线节流）** |

**微架构敏感度扫描（Sensitivity Sweeps）**：
- `TOP2BF16PS` 延迟/吞吐扫描：`(opLat, issueLat, numUnits)` $\in \{(8,2,1), (12,2,1), (8,1,1), (8,2,2)\}$；
- L1D MSHR 容量与水位线扫描：`MSHRs` $\in \{8, 16, 32\}$，$\tau_{\text{low}} \in \{6, 8, 10, 12, 16\}$；
- 结构化块稀疏度盈亏平衡点（Break-even Sparsity）扫描：`10%` $\rightarrow$ `90%`（步长 `10%`）。

---

## 5. 面向下游 Agent 的分阶段实操任务包（Task Packs M1–M5）

下游开发 Agent 请严格按 **M1 $\rightarrow$ M2 $\rightarrow$ M3 $\rightarrow$ M4（$\rightarrow$ 可选 M5）** 顺序推进，每完成一个里程碑必须通过对应的 **SDE + gem5 双重门禁** 并提交干净的 Git Commit。

### Task Pack M1：MLIR `ace` 方言构建、稠密算子融合与多 Tile 阻塞（预计周期：第 1–4 周）
- **输入文件**：`scripts/build_mlir_acev1.sh`、`include/ace/Dialect/ACE/*.td`、`lib/Conversion/ACEToLLVM/LowerACEToLLVM.cpp`
- **具体工程任务**：
  1. 在 `13950hx_Tailscale` 上执行 `bash scripts/build_mlir_acev1.sh` 构建包含 `mlir` 与 `acev1` 的 LLVM 24 工具链，并用 CMake 编译本仓库生成 `build/bin/ace-opt`。
  2. 补全 `LowerACEToLLVM.cpp`：将 `!ace.tile<16x64xf32>` 映射至 LLVM `x86_amx` 类型，将 `ace.tilezero`、`ace.top2bf16ps`、`ace.top4bssd`、`ace.tilemovrow`、`ace.tcvtrowps2bf16` 精准下降为 `@llvm.x86.acev1.*.internal` 内建函数。
  3. 实现 `ACEMultiTileBlockingPass` 与 `ACELinalgFusionPass`：支持 `1×8`、`2×4`、`4×2` 多 Tile 寄存器分块以及 `RMSNorm+QKV`、`SwiGLU (Gate+Up)` 寄存器驻留融合。
  4. 完善 `python/ace_compiler/fx_importer.py`：支持一键导出 Llama-3 / Mixtral 单层稠密投影与 FFN 为 MLIR。
- **验收门禁（Acceptance Gate M1）**：
  - `ace-opt` 通过全部 `mlir-opt` LIT 单元测试；
  - 生成的稠密融合 SwiGLU 与 QKV 内核通过 `sde64 -future-ag` 数值校验（相对误差 $< 10^{-2}$）；
  - 在 `gem5`（`ace-v1-o3`）ROI 计时中，稠密 FFN 端到端周期优于或持平 `LIBXSMM 2.0.0` 与 `oneDNN 3.14`，且融合内核相比未融合内核减少 `>= 15%` L1D 读写流量。

### Task Pack M2：`ACE-BSR` 64B 块稀疏、MoE 动态分桶与 `ACE-SMS` 软件流水（预计周期：第 5–8 周）
- **输入文件**：`include/ace/Runtime/ace_bsr.h`、`python/ace_compiler/bsr_packer.py`、`lib/Transforms/ACESwingModuloPipelining.cpp`、`include/ace/Runtime/ace_moe_bucket.h`
- **具体工程任务**：
  1. 实现 `ACEBSRSparsifyAndPackPass`：将 `linalg` 权重常量离线转换为 `64B` 对齐的 `ace_bsr_matrix_bf16_t` 结构，生成紧凑无分支的非零子块循环 IR。
  2. 实现 `ACESwingModuloPipeliningPass`（`ACE-SMS`）：构建数据依赖图（DDG），计算 `ResMII` 与 `RecMII`，自动对 `scf.for` 执行 Prologue / Steady-State Kernel（ZMM 奇偶双缓冲 + `T0..T7` 交错发射） / Epilogue 剥离变换。
  3. 实现 MoE 动态路由 Gather + `M`-Bucket 分发运行时，跑通 `Mixtral-8x7B`（Top-2）与 `Qwen3-30B-A3B`（Top-8）稀疏层。
- **验收门禁（Acceptance Gate M2）**：
  - 在 10%–90% 随机及 Wanda 真实剪枝权重上，与 FP32 参考结果通过 `sde64 -future-ag` 逐元素比对；
  - 在 `gem5` O3（无预取）下：50% `16×2` 块稀疏度的 `ACE-BSR + ACE-SMS` 相比稠密 `O1` 实现 **1.35×–1.75×** 计算周期加速，相比未做软件流水的朴素 `ACE-BSR`（`O2`）降低 **15%–30%** `MatrixOP` 空闲周期与流水线停顿。

### Task Pack M3：`AceSGPrefetcher` 微架构预取器与编译器描述符协同（预计周期：第 9–12 周）
- **输入文件**：`include/ace/Runtime/ace_sg_prefetch_abi.h`、`third_party/gem5-patches/sg_prefetcher_skeleton/`、`~/workspace/gem5`（`ace-v1-o3` 分支）
- **具体工程任务**：
  1. 在 `~/workspace/gem5/src/mem/cache/prefetch/` 下实现 `AceSGPrefetcher`（继承 `Queued` 预取器），注册 `Prefetcher.py` 与 `SConscript`，并在 `configs/ace/se_o3.py` 中增加 `--prefetcher={none,stride,imp,fdp,ace_sg}` 命令行开关。
  2. 实现描述符捕获、虚实地址翻译（复用 `Queued` 的 TLB translation 支持）、`k_pair_idx` / `token_idx` 异步索引预读取，以及 **L1D MSHR 水位线节流（超水位降级注入 L2）**。
  3. 在编译器中实现 `ACESGPrefetchInsertionPass`，自动根据循环 `II` 计算前瞻距离 $\Delta$ 并发射 `ace.sg_prefetch_config`。
  4. 在 `~/workspace/gem5` 提交干净 Commit 并通过 `git format-patch` 导出 `0004-mem-cache-add-ace-sg-prefetcher.patch` 存入 `third_party/gem5-patches/`。
- **验收门禁（Acceptance Gate M3）**：
  - 启用 `AceSGPrefetcher` 后，`sde64` 与 `gem5` O3 输出与无预取完全逐位一致（预取绝不破坏正确性）；
  - 在 Mixtral-8x7B / Qwen3-MoE 及 50%–75% 块稀疏负载上，`AceSGPrefetcher` 消除 `Stride` 的 `+8.96%` 负优化，L1D Demand Miss Rate 相对无预取降低 **30%–55%**，端到端周期相对 `Stride`/`IMP` 提升 **12%–25%**，MSHR 满停顿周期下降 **> 40%**。

### Task Pack M4：全模型系统评测、消融图表自动化与论文撰写数据冻结（预计周期：第 13–17 周，2027 年 3 月底前完成）
- **具体工程任务**：
  1. 在 `benchmarks/` 与 `scripts/eval/` 下构建自动化评测流水线，一键并行调度 `13950hx_Tailscale` 多核运行 `B0, B1, B2, O1..O5` 全矩阵实验，汇总 `stats.txt` 中的 `numCycles`、`ipc`、`dcache.overallMissRate`、`dcache.blockedCycles::no_mshrs`、`commitStats0.numOps` 等核心指标为 CSV。
  2. 生成论文所需的 Roofline 图、端到端加速比柱状图、消融瀑布图（Breakdown）、MSHR 停顿剖析图、稀疏度盈亏曲线与微架构参数敏感度热力图。
- **时间缓冲**：在 2027 年 4 月中旬（MICRO 2027 / ASPLOS 2028 / PACT 2027 截稿窗口）前留出至少 3–4 周纯论文打磨时间，最迟不晚于 **2027 年 5 月 31 日** 完成投稿。

### Task Pack M5-PIM（可选扩展：仅当 M1–M4 提前完成且精力充裕时启动）
- 开启 `-DACE_ENABLE_PIM_EXT=ON`，实现 `ACEOptionalPIMPartitionPass` 与 `DRAMSim3` / `Ramulator2` 存内银行 GEMV 协同仿真，作为论文最后 1–1.5 页的“异构存算扩展案例研究（Case Study: Extending to ACE-PIM）”锦上添花。
