# P5 分片数值验收

两个检查回答不同问题。首先，在相同分片方案下切换调度策略或切片参数，是否改变用户看到的结果？其次，改变浮点归约顺序后，贪心解码是否仍作相同选择？本文记录功能验证，不报告延迟和加速比。

## 合成 GQA 长请求

[完整摘要](p5_quality_sde.json) 包含 TP1、TP4，各自配合 K2/B3 与 K4/B4，以及 Serial、Cross、Adaptive 三种策略，合计 12 次 SDE 运行。每次均为四个 Prefill 线程和一个独立 Decode 线程，BF16 权重及输入、FP32 累加，Shared 布局。8 层模型有 8 个 Q 头与 4 个 KV 头，H=256，FFN=512。六条固定请求共 15 块 Prefill、189 个生成 token 和 183 步 Decode。最长请求在第 481 行 Prompt 后生成 32 个 token，正好使用 512 行 KV，下一行越界应被拒绝。

**固定分片时，六次运行的完整输出逐字节相同。** 每种 TP 选一份相同的输出对照独立 NumPy 参考，分别核对 48,384 个 logits、1,890,304 个有效 KV 元素。两种 TP 均 189/189 匹配，最大绝对 logits 误差为 1.1921×10⁻⁷，KV 误差为零。验收要求贪心选择一致、输出均有限、最大误差严格小于 0.01。脚本同时检查模型、请求、调度参数、派发事件、分批、捕获文件长度及摘要。任何缺失或损坏都不能视为通过。

默认独立 Decode 策略的 KV 阈值均为零。这里的 Adaptive 与 Cross 选择相同，单靠 12 次运行无法验证同一请求流中的策略切换。[额外集成测试](../../tests/framework/test_p5_quality.py) 对相同输入运行以 TTFT 为目标的部署选择与编译。实测选出 1×4、K4/B3，在同一条流里同时存在可并发但串行执行的时段，以及实际并发的时段。SDE 输出与 TP4 的 Serial 摘要逐字节一致。此检查只验证调度切换的数值语义。

**跨 TP 时，三条请求的贪心序列出现差异。** 下表中的步数从 1 开始。第 5 条沿用 [P4 Conv 窗口](p4_heldout_audit.json) 的已知分歧样例，其他请求为合成压力输入。这是针对边界设计的检查，不能把 3/6 推广成真实用户请求的分歧率。

| 请求 | Prompt | 生成 | 首次分歧 | 共有输入步数 | 可由间距确认的步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 17 | 48 | 31 | 31 | 28 |
| 2 | 63 | 40 | 6 | 6 | 4 |
| 3 | 66 | 32 | 无 | 32 | 32 |
| 4 | 97 | 20 | 无 | 20 | 18 |
| 5 | 16 | 17 | 3 | 3 | 1 |
| 6 | 481 | 32 | 无 | 32 | 32 |

TP1 在 O 和 Down 的累加前放入残差。TP4 先在各分片产生 FP32 部分和，按固定次序相加，再加残差。两条路径都能符合各自的参考结果，仍可能因浮点舍入和后续 BF16 转换出现差异。第 5 条第 3 步的 TP1 前两名差值为 0.003115，TP4 为 0.000477，而该步最大绝对 logits 差为 0.003859。

[比较函数](p5_quality.py) 只在两边输入完全一致的步上计算差异，包括第一次作出不同选择的那一步。之后生成历史已改变，不能把后续全部差异归为同输入计算误差。若 A 的前两名差值严格大于两端 logits 最大绝对差的两倍，则 B 必定仍选 A 的第一名。条件不满足时需要直接检查两个 argmax，不能由此断定两者一定不同。合成样本的 124 个共有输入步中，115 步满足这一充分条件，其余 9 步中 3 步作出不同选择。共同输入下，最大绝对 logits 差 0.006564，KV 差 0.023438。

## 官方 Qwen2.5-7B 分片

[真实权重摘要](p5_quality_qwen.json) 使用固定版本的四个官方 safetensors 文件，先核对 SHA-256、索引映射和形状，再逐层直接读取原始张量。独立参考复用 [NumPy 的运算顺序](../../tests/framework/oracle.py)，直接从原始分片构造矩阵。它不依赖 ACE 导出的权重布局。两条请求的 Prompt 各 6 个 token，分别生成 2 个和 1 个 token。两条都经过完整 28 层，三个贪心 token 均与 [Transformers 参考](../../tests/framework/qwen7b_reference.json) 和 [原 SDE 结果](p4_checkpoint_tp4.json) 一致。

**改变归约次序**。报告中的 `tp1_vs_tp4` 只比较两种 NumPy 参考。两个请求的 logits、K 和 V 最大绝对差分别为 0.074411、1.0 和 0.5，相对 L2 误差各自取两个请求较大值为 0.6082%、0.0638% 和 0.5758%。三个共有输入步均满足间距充分条件。这些跨 TP 差异不参与同 TP 实现验收。

**同一 TP4 下的验收**。原始 7B SDE 仅保存 token。为保留原记录，P5 在独立目录复用同一份 Shared 权重和 TP4 可执行文件，以 4 个 Prefill 线程、1 个独立 Decode 线程和 K4/B1 重跑，开启全量 logits、逻辑 KV 捕获。脚本校验新旧请求完全一致、SDE 执行记录相同、输入和输出文件完整，再用 `tp4_oracle_vs_sde` 比较独立 TP4 参考与新捕获。

| 请求 | logits 元素 | logits 最大绝对误差 | 有效 KV 元素 | KV 最大绝对误差 | 贪心选择一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 101 | 304,128 | 3.8147×10⁻⁵ | 200,704 | 0 | 2/2 |
| 102 | 152,064 | 2.5749×10⁻⁵ | 172,032 | 0 | 1/1 |
| 合计 | 456,192 | 3.8147×10⁻⁵ | 372,736 | 0 | 3/3 |

两条请求均通过最大绝对误差严格小于 0.01 的验收。记录包含 14 个调度周期、420 条 PIM 命令、一次跨请求并发和一步 Decode，不能据此估计长序列漂移率、任务准确率或服务性能。

## 复现

在配置好的 Linux 实验机项目根目录执行。运行前确保已有 ACE 编译器和 SDE。真实模型步骤需提供本地官方检查点目录 `MODEL`，以及由 `scripts/check_qwen7b_tp.sh` 生成的 `TP4_WORK`。脚本不下载模型。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d "$PWD/build/quality.XXXXXXXX")
p=experiments/placement
python3 -B "$p/p5_quality_sde.py" --work "$work/captures" --out "$work/sde.json"
python3 -B "$p/p5_quality_sde.py" --audit-only --work "$work/captures" --out "$work/recheck.json"
cmp "$work/sde.json" "$work/recheck.json"
python3 -B "$p/p5_quality_capture.py" --bundle "$TP4_WORK/bundle" --case "$work/real"
python3 -B "$p/p5_quality_qwen.py" --checkpoint "$MODEL" --work "$TP4_WORK" \
    --case "$work/real" --out "$work/qwen.json"
ACE_TEST_FRAMEWORK=1 python3 -B tests/framework/test_p5_quality.py -v
```

保留工作目录内的捕获和原始文件以便复核。仓库只保存摘要，含逐步最大误差、前两名间距、各层最大 KV 误差和来源摘要。相对 L2 误差用 A 的 L2 范数作分母，A 为零时记为 null。脚本校验同一批捕获重复核验的一致性，新的工具链和源码版本可能生成不同的可执行文件摘要。
