# ACE LLM 推理编译器项目清单

本清单服务于项目实现，暂不改论文正文。目标是把两条看似独立的路线合成为一条编译器流水线。

配套的论文证据链审查见[高水平论文项目缺口审查](PAPER_GAP_ASSESSMENT.md)。

> **统一目标**
>
> 构建一个面向 ACE 上 LLM 推理的专属编译器。编译器根据 Transformer 局部形状和 Panel32 权重布局，生成 ACE Prefill 的融合、分块与软件流水代码，同时把 Decode 的 GEMV、QK/PV 等阶段下放到 DDR DIMM-PIM，并输出可被运行时消费的阶段画像和异构调度计划。

## 路线合并方式

两条路线可以合并，但必须共享同一个中间表示、代价模型和运行时接口。

```text
模型配置/权重视图
        |
        v
形状与布局分析（GQA、TP/FFN 分片、Panel32、KV 地址）
        |
        +--> Prefill 优化
        |      - 激活打包复用
        |      - KV/线性尾部融合
        |      - ACE K 循环软件流水、预取、load/compute 交错
        |
        +--> 异构划分
               - ACE 执行 Prefill GEMM
               - DIMM-PIM 执行 Decode GEMV、QK/PV
               - 生成通道掩码、阶段依赖和发布协议
        |
        v
统一代价模型与 access profile
        |
        v
MLIR -> LLVM/ACE 指令 -> plan.json/plan.h -> 运行时 profile-driven 调度
```

当前源码已经具备若干基础组件。

| 编译器组件 | 当前实现 | 还需补的闭环 |
|---|---|---|
| Panel32 分块与激活打包 | `ACEPrefillTileBlocking` + `unified_plan.py` | 证明分块决策进入真实 7B 尺寸非零内核 |
| KV/线性尾部融合 | `ACEKVLayoutEpilogueFusion` | 补融合/未融合数值等价和搬运量消融，限定可安全融合的边界 |
| ACE K 循环流水 | `ACEScheduleAndPrefetch` | 证明双缓冲、预取和 load/compute 交错在同一工作量下改变了什么 |
| ACE–PIM 阶段划分 | `ACEDDRPIMPartition` | 让划分代价使用融合后的字节量和阶段时长 |
| 阶段画像与运行时计划 | `ACEAccessProfileEmission`、`ace_stage_profile.h`、统一 lowering receipt | 做 profile-disabled/profile-enabled 配对，证明画像真的改变运行时决策 |

第一阶段完成后，论文可以把编译器描述为“有可复核 lowering 和正确性闭环的 ACE–PIM 专用编译器”。第二阶段完成后，才可以把“融合/流水线与异构并行联合优化”作为核心方法主张。

## 第一阶段：工程正确性封口（现在加入清单，P0）

这一阶段不追求更多性能数字，先保证后续每个优化都有可追溯的语义和统一输入。

- [ ] **冻结环境与输入**
  - 固定 `research/p90-verified-plans`、LLVM/MLIR、gem5 补丁、模型配置、线程数、通道映射和计时窗口。
  - 13950hx 用于构建、SDE、gem5 和原始记录核对，hepout 用于独立复核或长作业。两端使用同一提交和配置摘要。
- [ ] **真实 7B 尺寸的非零功能链**
  - 现有入口是 `tests/framework/test_tensor_prefill.py::test_dense_qwen7b_layer` 和 `tests/framework/test_tensor_kernels.py::test_7b_sde`，需要在实验机打开 `ACE_TEST_TENSOR_7B=1` 运行并保存原始产物，不需要重新开发一套 7B kernel。
  - 在当前冻结编译器下，使用 7B 的真实 `(M,N,K)`、非零 BF16 权重和激活，至少验证一层的 Q/K/V/O/Gate/Up/Down。
  - 覆盖 TP4、FFN8 分片和共享 Panel32 权重视图，比较 ACE 输出、KV 发布和 FP32/BF16 reference。
  - 最小验收是单层或少量层的逐元素误差、地址范围、分片结果和发布顺序全部通过。完整 28 层服务属于后续扩展，不是本阶段门槛。
- [ ] **融合语义正确性**
  - 对 `fuse-kv-epilogue`、`fuse-linear-epilogue` 分别做开关对照。
  - 检查 FP32 累加、BF16 转换、KV PIM 布局、残差/偏置/激活顺序，以及未融合路径的结果等价。
  - 暂不把 QKV 或 Gate/Up 的跨算子融合写成已完成能力，除非 IR 和数值测试都能证明中间值生命周期安全。
- [ ] **流水线语义正确性**
  - 对 `sw-pipeline`、`interleave`、`prefetch-dist` 做开关检查，确认 K-pair 归约顺序、边界块和尾块不变。
  - 保存 pass 输入、优化 IR、LLVM、目标文件、调用表和 SHA-256，建立 pass -> IR -> object -> dispatch 指纹。
- [ ] **现有异构链回归**
  - 保留 Prefill ACE、Decode DIMM-PIM、KV 可见性、跨请求依赖和 SDE/gem5 输出一致性检查。
  - C/B/Auto 使用相同工作量和相同运行时策略，先确认比较口径，暂不把交叠 tick 直接称作净加速。
- [ ] **自动规划适用域记录**
  - Qwen2.5-7B 网格上的默认规则目前几乎都关闭 N 分条。若要称为通用自动规划器，增加一个解析式正向控制形状；否则把规则限定为该形状域内的可验证排除条件。

**第一阶段验收产物**

1. `7b_nonzero_correctness.json`，记录七类投影、分片、KV 和误差。
2. 每个融合/流水开关的一对 IR、目标文件和数值检查结果。
3. 一个可离线运行的 `verify_stage1.py`，只读取原始产物，不重新解释计时。
4. 一页配置摘要，列出模型、ISA、编译器提交、gem5 提交和地址映射。

## 第二阶段：统一编译器主线（P0/P1，可合并实施）

第二阶段不是“先做异构并行，再另做 Prefill 优化”。两部分必须通过同一个 `stage_profile` 和代价模型联动。

### 2.1 统一编译决策

- [ ] 形状分析先决定局部 `(m,n,k)`、GQA 头分片、Panel32 步距、K-block、输出布局和中间缓冲区生命周期。
- [ ] Prefill 优化同时产生三类信息：激活打包字节、ACE 指令/归约工作量、KV/输出发布字节。
- [ ] 异构划分读取这些信息，决定 Prefill 留在 ACE、Decode GEMV/QK/PV 下放 DIMM-PIM、通道掩码、分阶段发布和门控方式。
- [ ] `ACEAccessProfileEmission` 输出至少包含 `fusion_kind`、`buffer_lifetime`、`prefetch_distance`、`ace_bytes`、`pim_bytes`、`kv_publish_bytes`、`pipeline_mode` 和 `channel_masks`。
- [ ] 运行时根据 profile 选择 Serial/Cross/门控路径，并记录选择原因、回退原因和实际阶段终点。

### 2.2 Prefill 融合与流水线的最小实现边界

按风险从低到高实施。

1. **必须先完成** `Linear -> BF16 转换 -> KV-PIM 布局/发布`，以及已有的线性尾部 Bias/Residual/ReLU 融合。
2. **随后验证** 同一输入的 Q/K/V 或 Gate/Up 是否能共享激活打包和预取窗口。共享打包不等于把非线性算子错误地合并，任何跨算子融合都要保留消费者依赖和数值顺序。
3. **最后接入** K-loop 双缓冲、load/compute 交错和距离预取，使融合后的生产者直接喂给下一个阶段，减少中间写回。

不把“QKV 一次 GEMM”作为默认前提。GQA 的 K/V 维度、Panel32 对齐和共享权重地址可能使它只适用于部分形状，编译器应能回退到独立投影。

### 2.3 最小证据矩阵

实验服务于组合关系，只保留能改变核心结论的对照。

| 对照 | Prefill 融合 | ACE 流水线 | 异构策略 | 目的 |
|---|---|---|---|---|
| U | 关闭 | 关闭 | 固定 | 未优化 ACE 基线 |
| F | 开启 | 关闭 | 固定 | 只测算子融合 |
| P | 关闭 | 开启 | 固定 | 只测软件流水/预取 |
| FP | 开启 | 开启 | 固定 | 证明两者是否可组合 |
| FP-fixed | 开启 | 开启 | 固定 controller | 与画像无关的异构基线 |
| FP-profile | 开启 | 开启 | profile-driven | 证明编译器画像改变阶段决策 |

每个点只需要统一工作量下的以下指标。

- Prefill 端点、ACE `MatrixOP/MatrixMov`、主机读写字节和 KV 发布字节。
- 联合窗口共同完成时间、Prefill/Decode 各自终点、门控等待、PIM 命令数和回退次数。
- 融合/未融合以及串行/并行的数值一致性。

最小运行规模是一个真实 7B 尺寸层窗口、一个 M16/M32 尾块和一个 M64 主块，再加一个跨请求联合窗口。无需复制大量 M16/M32/M64 或完整服务压测，除非论文主张扩大到服务级收益。

### 2.4 论文主张与实验出口

第二阶段若通过，允许采用以下受约束主张：

> 编译器利用 ACE 的 Panel32/向量供数和 Prefill 的大矩阵形状，把可安全融合的输出尾部、激活打包和 K-loop 访存流水化，并将 Decode 的 GEMV/QK/PV 映射到 DIMM-PIM。融合与流水线产生的阶段画像进一步驱动跨请求阶段调度，在共享权重和固定内存协议下减少 Prefill–Decode 联合窗口的共同完成时间。

仍然不能直接推出通用 CPU/NPU+PIM 框架、真实芯片加速、所有模型都有效或完整服务 SLO。那些结论分别需要新的后端、硬件校准或服务级实验。

## 第三阶段：可选扩展（只有主张扩大时才启动）

- [ ] 第二个稠密模型或未见形状，支持超出 Qwen2.5-7B 网格的泛化主张。
- [ ] 真实 28 层非零 Qwen 服务回放，报告 TTFT、TPOT/ITL、吞吐和尾延迟。只有保留“服务级异构并行”主张时才是必需证据。
- [ ] profile 驱动的 ACE/NPU + PIM 三引擎后端。当前 `hostEngine` 选项可作为接口预留，但不能把建模结果写成已验证硬件收益。
- [ ] LPDDR-PIM 或其他内存芯片 PIM。需要重新校准通道、可见性、缓存属性和布局契约。

## 当前决策

- **路线选择**：合并为“ACE-aware Prefill 优化 + ACE–DIMM-PIM 异构编译器”，不拆成两篇互不相关的优化工作。
- **先后顺序**：先完成第一阶段的真实 7B 非零正确性和融合/流水线语义闭环，再做第二阶段的 2×2 组合消融与 profile 配对。
- **停止条件**：如果 FP 相比 F/P 没有独立收益，仍保留融合和流水线作为编译器机制，但不把它们相乘为一个虚构的总加速；如果 profile 没有改变运行时决策，异构调度只能作为固定策略实现，不能称为编译器-微架构反馈闭环。

## 非实验性实现缺口

这些事项改变编译器的真实能力或接口语义，优先级高于扩大实验矩阵。

### P0 编译器语义和结构

- [x] **打通单一编译目标对象**
  - `CompileTarget` 统一约束 full-layer、tail/tensor 变体、stage profile 和运行时计划。当前 addressed backend 明确拒绝尚未实现的非 addressed Decode、非 512 KiB L2 和不支持的 batch/channel 组合。
  - `unified_plan.py` 生成可复现的融合、K/N blocking、SWP、预取和 ACE/PIM 计划，MLIR receipt 回写实际 lowering。仍需用真实 7B 非零输入完成第一阶段验收。
- [x] **让 Prefill 优化结果进入异构代价模型**
  - 统一计划记录融合、K/N blocking、软件流水、预取距离、KV publication 和关键路径策略。tensor stage profile 记录统一计划指纹，MLIR receipt 记录实际 SWP/融合属性。
  - 仍需通过第一阶段配对实验确认这些静态计划在真实 7B 工作量上改变了阶段终点和联合窗口。
- [x] **修正声明但未生效的 Pass 选项**
  - 当前固定 ACEv1+DDR-PIM 主线在 fusion pass 入口拒绝非默认 `num-channels=4`、`num-banks=16`、`pim-granularity=1` 和 `use-tcvtrow=true`，避免生成与 ABI 不一致的 bundle。后续若需要参数化布局，必须重新打通 `KVPublishOp`、运行时和 gem5 描述符。
- [ ] **把融合和流水线从属性启发式升级为显式 IR 语义**
  - 当前 Pass 通过 `ace.*_candidate` 属性寻找循环。建议增加显式的 fusion group、producer/consumer buffer、pipeline stage 和 visibility token，明确哪些中间值可以消除写回，哪些边界必须保留。
- [x] **形成编译期到运行时的真正反馈链**
  - runtime scheduler 现在记录编译器选中的 pipeline mode、fallback reason、PIM partition descriptor 和执行结果字段。bundle manifest 记录 compiler plan schema/version，tensor profile 绑定统一计划 SHA-256。
  - replay 中的动态 profile policy 仍是可选入口，尚未把所有 service cadence 自动切换为 profile policy。该项属于运行时策略扩展，不影响当前固定 addressed 主线的可执行性。

### P1 方法和性能优化

- [ ] **激活打包跨算子复用**
  - 当前 Q/K/V 以及 Gate/Up 仍按投影分别处理。可把同一输入的激活打包提升到共享 producer，配合消费者计数和生命周期分析，减少重复 pack、load 和释放。
- [ ] **从 K-loop 流水扩展到层内 producer-consumer 流水**
  - 现有 `ACEScheduleAndPrefetch` 主要优化单个 GEMM 的 K 循环。下一步应让 Q/K/V 产生的 tile 直接进入 RoPE、KV 写回或注意力阶段，减少完整投影后的中间落地。
  - 层边界仍需保留，避免为了追求流水而破坏因果依赖和 KV 可见性。
- [ ] **尾块负载均衡**
  - M16 尾块的注意力和 FFN 使用不同 worker 数，当前主要依赖静态网格。可增加 worker group 复用、barrier 合并或尾块专用调度，减少短块下的线程空转。
- [ ] **PIM 命令描述符批处理**
  - Decode 仍以单向量 GEMV、QK、PV 命令为基本单位。可在不改变 PIM 语义的前提下合并同层、同通道和同 KV 版本的描述符，减少门铃、队列和 fence 开销。
- [ ] **代价模型统一化**
  - 当前分块、移动量、阶段画像和 hetero schedule 各自有部分公式。需要一个统一的目标函数，同时考虑 ACE 计算、激活转换、KV 发布、DDR 争用、PIM 非抢占区间和关键路径，而不是分别最小化局部字节量。

### P2 结构和思路扩展

- [ ] **明确 fallback 编译路径**
  - 对不满足 Panel32、GQA 分片或 K/N 对齐的形状，提供通用向量或 scalar fallback，或者把支持域写成编译器契约并在入口拒绝。高水平论文需要说明编译器的适用域和失败模式。
- [ ] **硬件校准接口**
  - 把 ACE 吞吐、DDR 带宽、PIM 启动、KV fence 和非抢占窗口作为可替换 calibration profile，而不是散落在 C++、Python 和 gem5 参数中的常数。
- [ ] **INT8 后端作为泛化检查**
  - BF16/FP32 是主线。INT8 只有在想声称 ISA 编译器具有数据类型泛化时才启动，不能在主线尚未封口时分散精力。
- [ ] **CPU/NPU+PIM 与 LPDDR-PIM**
  - 这些属于后续后端扩展。当前只保留接口抽象，不把建模选项写成已验证的硬件贡献。

