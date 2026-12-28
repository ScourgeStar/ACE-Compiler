# 面向高水平论文的项目缺口审查

> 本文保留 P91 之前的审查与原始 E0–E5 设想。请以[当前项目清单](PROJECT_CHECKLIST.md)、[P92 的事前协议](../experiments/p92/PROTOCOL.md)和[实际结论](../experiments/p92/README.md)作为实施依据。已复用的证据无需重复运行。

本文件只审查项目实现和论文证据链，不修改论文正文。审查对象是统一流程

```text
形状与 Panel32 布局
  -> Prefill 融合、分块、软件流水和预取
  -> ACE Prefill GEMM 与 DIMM-PIM Decode GEMV/QK/PV
  -> access profile 与异构调度计划
  -> profile 驱动运行时
```

## 总体判断

当前项目已经具备四层编译器骨架和较完整的功能链。现有结果能够支持以下较窄结论。

> 在固定 shared Panel32 权重、ACE/PIM 分工和建模的内存系统下，编译器可以为 Qwen2.5-7B 的局部形状生成合法 ACE Prefill 和 DIMM-PIM Decode 代码，并验证激活打包循环、共享权重地址和跨请求依赖。

距离高水平论文的主要差距不是缺少更多形状，而是缺少四层之间的因果证据。当前主计时能看到 C/B/Auto 的打包循环变化和联合窗口变化，但没有同时证明 Prefill 融合、ACE 软件流水、profile 决策各自带来了什么，也没有证明这些优化组合后改变了异构调度。

## 按流程逐层审查

### 形状与 Panel32 布局

**已有内容**

- GQA、TP4、FFN8、local M16/M32/M64 和 Panel32 权重视图已经进入编译器。
- 共享权重、列分片、K 分片和物理步距有地址函数和 SDE 检查。
- `test_tensor_prefill.py::test_dense_qwen7b_layer` 与 `test_tensor_kernels.py::test_7b_sde` 已提供真实 7B 尺寸的非零 opt-in 入口。
- valid M 尾块和小 active grid 已有单元测试。

**论文必须补齐**

- 在实验机运行并归档 opt-in 的 7B 非零结果，不能只引用 zero-weight timing fixture。
- 选一个真实 7B 单层或少量层，列出 Q/K/V/O/Gate/Up/Down 的局部形状、valid/padded M、分片、最大误差、KV 地址和可见性结果。
- 至少包含一个尾块，例如 valid 17 到 local 16，或 valid 33 到 local 32/64 的实际输出检查。

**不需要现在补**

M8、稀疏、INT8、LPDDR、任意 K/N 网格和第二个后端。除非论文准备声称通用编译器或跨内存技术泛化。

### Prefill 融合、分块与软件流水

**已有内容**

- `ACEKVLayoutEpilogueFusion` 支持 KV PIM-native BF16 写回和线性尾部融合。
- `ACEScheduleAndPrefetch` 支持 K-loop 软件流水、load/compute 交错和预取。
- Panel32 分块与激活打包选择已有 IR、目标文件和指令计数审计。

**论文必须补齐**

1. 明确定义融合边界。当前能直接支撑的是 Linear 到 BF16 转换到 KV 布局/发布，以及 Bias、Residual、ReLU 等尾部融合。QKV 或 Gate/Up 跨算子融合不能默认写成已完成能力。
2. 对同一真实 7B 单层做 fused/unfused 配对，至少检查 Prefill-only 和 1P+1D cross 两个窗口。
3. 同时报告数值、KV publication/visible bytes、主机流量、`MatrixMov` 和窗口终点。融合收益不能和 C 到 B 的激活分条收益合并为一个数字。
4. 对软件流水做开关对照，证明生成的目标文件和执行计数确实发生变化。只看到 IR 属性或 pass 名称不足以形成性能证据。

### ACE Prefill GEMM 与 DIMM-PIM Decode

**已有内容**

- ACE dialect、`ACEDDRPIMPartition`、Panel32 lowering、KV 融合、软件流水和 DDR-PIM ABI 已打通。
- 目标文件、MLIR、运行时描述符和 SDE 功能链可以相互核对。
- 小模型跨请求执行、KV fence 和依赖图已有验证。

**论文必须补齐**

- 形成一条可重放的 lowering 到 instruction 到 runtime descriptor 指纹链，并把真实 7B 非零结果挂到同一编译提交。
- 明确所有时延是 gem5/软件模型结果。当前没有真实 ACE 或 DIMM-PIM 的物理校准。
- 若保留硬件级加速主张，至少增加 ACE 计算率、DDR/PIM 带宽和启动开销的校准或敏感性边界。否则结果必须限定为 modeled machine。
- `paired_in_flight_ticks` 只能作为在途区间，不能单独解释为 ACE 和 PIM 的净重叠加速。应报告双方终点、持续时间和等待分解。

### Access profile 与异构调度计划

**已有内容**

- `ACEAccessProfileEmission`、`ace_stage_profile.h` 和 Controller-v2 已存在。
- Serial、立即并行、门控路径以及请求依赖和 KV 可见性接口已经有实现。

**论文必须补齐**

- 目前主 timing 固定了 placement、PIM 参数和 controller，因而没有证明 profile 的独立作用。
- 必须固定生成的 kernel、权重布局和 PIM 命令，只切换 `profile-disabled` 与 `profile-enabled`。
- 选择 Prefill-dominated 和 Decode-dominated 各一个窗口，比较 serial、immediate、profile-driven 三种路径。
- 报告预测阶段时长与实际阶段时长、选择的 gate action、联合窗口、Decode wait 和关键路径终点。
- 若 profile 不改变运行时决策，就把异构调度写成固定策略实现，不能称为编译器与微架构反馈闭环。

## 最小正交实验矩阵

| 编号 | 配置 | 目的 | 必须报告 |
|---|---|---|---|
| E0 | 7B 非零单层，含尾块 | 证明代码生成确实面向 LLM 张量 | 输出误差、KV 地址、分片、发布顺序 |
| E1 | fused 与 unfused，Prefill-only 和 1P+1D | 识别算子融合贡献 | `MatrixMov`、主机流量、KV 可见字节、端点 |
| E2 | 关闭/开启软件流水与预取 | 识别 ACE 微架构优化贡献 | 目标文件差异、指令计数、Prefill 端点 |
| E3 | 既有 C/B/Auto | 识别激活分条和循环顺序贡献 | `MatrixMov`、共同完成时间、双方终点 |
| E4 | 相同 kernel 与 placement 下 serial/immediate/profile-driven | 识别 profile 调度贡献 | 预测误差、gate action、联合窗口、等待 |
| E5 | 全部优化开启与固定策略 | 证明组合关系 | 是否出现独立交互，不能简单相乘收益 |

E0 到 E4 是当前主线的最低证据链。E5 只需要一个代表性真实 7B 窗口，不需要扩展为大规模服务压测。

## 当前可以和不能写的主张

### 补齐 E0 到 E4 后可以写

编译器利用 ACE 的 Panel32 供数约束和 Prefill 大矩阵形状，联合选择安全的输出融合、激活打包、K-loop 软件流水和预取方案，并把 Decode 的 GEMV、QK/PV 映射到 DIMM-PIM。编译器生成的阶段画像被运行时用于跨请求阶段调度，在共享权重和固定内存协议下减少联合窗口的共同完成时间。

### 当前仍不能写

- 通用 CPU/NPU+PIM 编译器。
- 普遍优于 AMX、GPU 或其他 PIM 分工。
- 真实 ACE 芯片或真实 DIMM-PIM 的硬件加速。
- 所有 LLM 和所有形状都有效。
- 完整 7B 服务的 TTFT、TPOT、P99 或吞吐收益。
- 融合、软件流水和异构调度收益可以直接相乘。

完整 28 层非零服务回放只有在论文把主语扩大到服务级收益时才是必要实验。若论文保持编译器和有限联合窗口主线，E0 到 E5 已经构成合理的停止条件。

