# ACE 与 DDR-PIM 跨请求推理框架

**当前入口**　先读[跨请求框架运行与验收指南](FRAMEWORK_GUIDE.md)。现有模型包可离线推理、按物理时间[回放](TIMED_REPLAY.md)、作为常驻服务接收请求，并展开整批依赖图。28 层 Qwen2.5-7B 已验证主机数值路径和常驻接纳，第 0 层七个投影单独通过 SDE。24 层 Qwen2.5-0.5B-Instruct 已验证整网 SDE。gem5 O3 验证覆盖小模型。下文保留接口细节和早期记录。

**当前范围**　稠密 BF16 Llama / Qwen2，x86 ACE 执行 Prefill 的七个投影，DDR DIMM-PIM 执行 Decode 的线性 GEMV 和逐头 QK、PV，主机负责其余算子和采样。采用固定的 DDR5 四通道、2+2 隔离、64 行分块及暂存发布。串行对照保留全部张量、地址和请求顺序。本阶段不选择最优切分，不用校验运行时间证明性能。

## 1　从固定测试到可复用的执行流程

| 原有缺口 | 当前入口 | 仍保留的约束 |
|---|---|---|
| 模型尺寸和权重格式写在测试程序里 | [模型导入](../python/ace_compiler/weights.py)核对配置、形状、权重类型、分片索引和矩阵转置。支持绑定或独立输出头、QKV 偏置 | 仅 BF16、普通 RoPE、全因果注意力和 SiLU。不会自动量化或下载模型 |
| 编译器只给出通道、策略及聚合耗时 | [MLIR 分区 Pass](../lib/Transforms/ACEHeteroPasses.cpp)导出逐层命令表和主机、ACE、PIM、KV 依赖图。[编译入口](../python/ace_compiler/pipeline.py)检查七个投影与 LLVM 回调，生成同源的 `plan.json` 和 `plan.h` | C 运行时按既定次序执行主机算子，[图跟踪器](../runtime/ace_graph.c)按请求和层核对依赖 |
| 一个驱动写死三条 Prompt、两槽、三步输出 | [请求入口](../python/ace_compiler/requests.py)和 [C 队列](../runtime/ace_queue.c)支持离线、纳秒回放、常驻接纳及边界取消 | 离线轮次只表达顺序。常驻服务监听实验机回环地址 |
| KV 生命周期随测试下标隐式切换 | [执行引擎](../runtime/ace_inference.c)将请求 ID、层和槽号分开，复制并发布有效 KV，退役后复用 | 固定容量的连续 KV 槽，无分页换入或超量分配 |
| 数值执行、提交与比较相互耦合 | [统一命令行](../python/ace_compiler/__main__.py)支持编译一次、多批执行。[独立参考](../tests/framework/oracle.py)一次读入完整前缀，逐步反馈自己的贪心结果 | 当前为单进程、单调度线程、贪心生成，每次最多一条逻辑 PIM 命令在途 |

```mermaid
flowchart TD
    cfg[配置和 BF16 safetensors] --> build[模型导入和校验]
    build --> ir[MLIR 七个投影和逐层 Decode 命令表]
    ir --> code[LLVM 与 ACEv1 机器码]
    build --> data[BF16 权重和模型元数据]
    data --> bundle[模型包与校验摘要]
    code --> bundle
    req[JSON 请求或本地分词器] --> queue[FIFO 接纳与 Decode 轮转]
    bundle --> rt[推理运行时]
    queue --> rt
    rt --> pre[ACE 新请求的 Prefill 块]
    rt --> dec[PIM 多个旧请求各执行一个 Decode 步]
    pre --> host[主机因果注意力与完整前缀发布]
    dec --> host2[主机 softmax、残差与激活]
    host --> sample[词表投影与贪心采样]
    host2 --> sample
    sample -->|还有 token| queue
    sample -->|EOS 或达到上限| endreq[释放 KV 并记录结果]
```

### 一轮的语义

1. 等待请求按到达轮次、输入顺序接纳。槽不足时保留等待项，优先让已有请求继续完成。没有任何活动请求时跳到下一次到达。
2. 每轮最多处理一个 Prefill 块，另选最多 B 个已就绪的请求各执行一步 Decode。B 取 `--decode-batch` 与可用槽数的较小值。按槽轮转，从上轮最后一个 Decode 槽的后继开始。每个活动槽最多入选一次，两个阶段的请求互不相同。
3. Prefill 只把有效行加入前缀。每层使用绝对 RoPE 位置并访问此前各块的 KV。完整提示的最后一个有效位置产生第一个输出 token。
4. 下一轮起，Decode 回填上一个 token 的嵌入，生成新 K/V，发布长度，执行逐头注意力和剩余投影。每步的 KV 行数由已发布前缀决定。
5. 两阶段均完成才确认本轮。缺少任意一个采样结果时，队列拒绝整批确认。遇到 EOS 或生成上限后停止，先保存所需结果，再释放各层 KV。若实际输出 G 个 token，保存的有效行数为 P + G − 1。

以[四条短请求](../examples/framework/batch.json)和三个 KV 槽为例，B 为 2 时的实测顺序如下。每个请求在完整 Prefill 后至少等到下一轮才能进入 Decode。

| 轮次 | ACE Prefill | 按提交顺序排列的 Decode 请求 | 本轮结束时释放的槽 |
|---:|---:|---|---|
| 0 | 101 | 无 | 无 |
| 1 | 7 | 101 | 无 |
| 2 | 42 | 7、101 | 无 |
| 3 | 无 | 7、42 | 1、2 |
| 4 | 203，复用槽 1 | 101 | 1、0 |

[Decode 执行器](../runtime/ace_decode_progress.c)在每层的 Q、K、V、O、Gate、Up、Down 投影处推进整个批次。每个请求保有独立的隐藏状态、工作区、指令位置和 KV 所有权。逐头注意力同步完成，临时分数和概率可以复用。每条 PIM 命令处理一个向量，换请求前必须收回前一条结果。每个投影阶段仅最后一个请求的 GEMV 可以在独立 Prefill 推进期间保持在途。编译器沿用单向量命令，运行时决定本轮有几个请求执行这套命令。

## 2　复现与使用

在 `13950hx` 的 `~/workspace/ACE-Compiler` 下使用。实验主机已有 LLVM 24 ACEv1、MLIR 22、SDE、GCC 和打过[十四个补丁](../third_party/gem5-patches/README.md)的相邻 gem5。Python 需要 3.11 或更新版本。`--verify` 需要 NumPy，文本接口额外需要 Hugging Face `tokenizers` 和与模型匹配的本地分词器。脚本会识别实验机已解包的依赖，不修改系统环境。

### 一键功能验证

```bash
bash scripts/check_framework.sh --gem5
```

脚本构建独立的 `build/ace-framework`，执行队列、模型、编译、运行时、参考模型和旧接口测试，然后在 gem5 上跑单 Decode 和多 Decode 用例。多 Decode 用例分别运行交错与串行，要求输出摘要一致且在途记录符合各自策略。去掉 `--gem5` 可只做主机与 SDE 检查。若需要复测现有 Llama 检查点的转换，运行前导出 `ACE_TEST_LLAMA_MODEL` 指向其目录。没有本地检查点或 `tokenizers` 时，测试会显式跳过对应可选项。

### 编译一次，运行多批

```bash
# 已执行上面的一键检查时，无须再次构建编译器
ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework" bash scripts/build_ace_compiler.sh
job="$(mktemp -d "$PWD/build/infer.XXXXXXXX")"
bash scripts/ace.sh build --config models/qwen-tiny-cross.json --out "$job/model"

# 只返回 token，使用一槽检查回压
bash scripts/ace.sh run --bundle "$job/model" --slots 1 \
  --requests examples/framework/tiny.json --out "$job/one-slot"

# 复用同一模型，换五条变长请求并开启完整校验
bash scripts/ace.sh run --bundle "$job/model" --slots 3 --decode-batch 2 --verify --engine gem5 \
  --requests examples/framework/requests.json --out "$job/cross"
```

单独提供 `--config` 时使用确定性合成权重。指定 `--model` 可读取本地的 `config.json` 和单文件或索引分片的 BF16 safetensors。实验机的两层检查点可这样编译。

```bash
bash scripts/ace.sh build --model "$HOME/workspace/ace-checkpoint-oracle.EOMovE/model" \
  --out "$job/llama"
bash scripts/ace.sh run --bundle "$job/llama" --verify \
  --requests examples/framework/requests.json --out "$job/llama-check"
```

每次指定新的输出目录。模型包保存编译时配置、各阶段 IR、计划、权重、主机、SDE 与静态 gem5 客体，以及 SHA-256 摘要。运行时核对模型包，拒绝混用权重、计划或客体。`run` 默认 `--engine sde --policy cross --slots 2 --decode-batch 1`。选择 `--policy serial` 时，同一轮内先完整执行旧请求的 Decode 批次，再执行新请求的 Prefill，保持可比的接纳次序和槽位。

### 使用真实 Qwen2.5 权重

实验使用 [Qwen2.5-0.5B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 的 `config.json`、`tokenizer.json`、`model.safetensors`，原始权重的 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。以下命令只使用本地文件。模型和依赖留在实验机的 `build/`，不随代码分发。

```bash
model="$PWD/build/qwen05-official"
job="$(mktemp -d "$PWD/build/text.XXXXXXXX")"
bash scripts/ace.sh build --model "$model" --out "$job/model"
bash scripts/ace.sh run --bundle "$job/model" --tokenizer "$model/tokenizer.json" \
  --requests examples/framework/qwen_prompts.json --slots 2 --decode-batch 2 --verify --out "$job/chat"
bash scripts/ace.sh run --bundle "$job/model" --tokenizer "$model/tokenizer.json" \
  --requests examples/framework/qwen_batch.json --slots 3 --decode-batch 2 --verify --out "$job/batch"
```

独立复核直接用 Transformers 的 `Qwen2ForCausalLM.forward` 读取原始权重，逐条推理，比较分词、贪心 ID、停止条件。实验版本为 CPU PyTorch 2.9.1、Transformers 4.57.6、tokenizers 0.22.1。可用单独的 `ACE_HF_PYTHONPATH` 指向这些包，避免影响编译器环境。

```bash
export ACE_HF_PYTHONPATH="$PWD/build/qwen-reference.GbIbpbjH/pkgs"
bash scripts/check_qwen.sh "$model" --compare-existing "$job/chat" "$job/batch"
# 从头编译、运行并对照两种参考精度时，直接运行 bash scripts/check_qwen.sh "$model"
```

### 请求和输出

以下是一份有效的请求文件。ID 必须为唯一的非零 32 位无符号整数。`arrival_epoch` 默认为 0。同轮内保持文件顺序。请求上限包含 Prefill 产生的第一次采样。`eos_token` 省略或填 null 时按指定长度生成。

```json
[
  {"id":101, "prompt":[1,9], "max_new_tokens":3, "arrival_epoch":0},
  {"id":7, "prompt":[1,20,87], "max_new_tokens":4, "arrival_epoch":1, "eos_token":236}
]
```

使用文本时，将 `prompt` 替换成 `"text": "输入文本"`，并在 `run` 中提供 `--tokenizer /path/to/tokenizer.json`。分词器负责定义特殊 token 的插入方式。框架禁用自动截断、自动补齐并检查词表范围。输出文本只解码新生成的 ID。现有 Llama 检查点未附带匹配的分词器，实验使用明确的 token ID。另用构造的 WordLevel 词表对文本接口做往返测试。

- `result.json` 包含每条请求生成的 token、有效 KV 长度、停止原因、内存计划、命令数和执行记录。`execution.events` 的四个位置依次是轮次、Prefill 请求 ID、首个 Decode 请求 ID、有效输入行数。ID 为 0 表示该阶段本轮没有请求。`decode_batches` 与事件逐轮对应，给出全部 Decode 请求 ID。独立回放检查接纳顺序、轮转、槽位、长度和各项计数。
- `paired_steps` 统计交错执行的轮数，`paired_decode_steps` 统计这些轮次里的 Decode 总步数。串行模式保留相同调度记录，两项均为 0。`paired_in_flight_ticks` 在 gem5 中累计最后一个 Decode 请求的投影从提交返回到设备完成或开始等待中较早时刻的间隔。此间隔包括主机指令，不能当成 ACE 与 PIM 同周期忙碌的精确交集。SDE 只做功能验证，这项为 0。`publications` 只统计完整提示按层发布的次数。
- `run --verify` 开启完整输出，比较所选功能后端的两种执行顺序与独立 NumPy 结果。若选 gem5，还要求模拟器的记录与 SDE 逐字节相同。结果文件中的 `verified` 表示执行了这整套数值检查。未指定时仍检查输入、停止条件、调度因果性、槽位、命令计数和返回 token，跳过完整 KV 与词表回读。
- `oracle.json` 给出逐请求误差及贪心结果。参考实现按完整逻辑前缀计算，不使用运行时的分块缓存和调度。判据为 token 一致且 logits、KV 最大绝对误差均不超过 0.01。
- `gem5-cross/gem5/` 或 `gem5-serial/gem5/` 保存模拟配置、客体输出和原始统计。框架要求恰好一对 ROI 标记，核对首个统计区间以及设备配置、MatrixOP、PIM MAC、矩阵字节、通道归属、分片完成和刷新逾期。PIM 侧按权重或 KV 的物理地址分配通道与 rank，功能内存接口执行数值读写。内部 bank 读写、归约网络和硬件缓存一致性仍是简化模型。`--verify` 会在 ROI 内额外回读 KV，仅用于功能验证。

## 3　接口与边界

- [C 执行 API](../include/ace/Runtime/ace_inference.h)将只读模型计划 `ace_program_t`、请求批次 `ace_batch_t` 和动态结果 `ace_result_t` 分离。调用方在 `ace_execute` 返回后用 `ace_result_destroy` 释放输出。每次启动客体都会重新装载权重。MLIR 回调和 MMIO 设备限制同一时刻只能有一个执行上下文。
- [C 队列 API](../include/ace/Runtime/ace_queue.h)用 `ace_queue_init_batch` 设定批量上限，`ace_queue_next` 预留、`ace_queue_commit_batch` 整批确认，未确认时重复获取会返回同一轮。队列的请求索引数组会在下一轮复用，运行时为历史事件单独复制。兼容原单请求封装。
- [命令 ABI](../include/ace/Runtime/ace_addressed_pim.h)中，`[op, k, n, column]` 表示操作、归约维、输出维和头的列偏移。操作 1 为线性 GEMV，2 为 QK，3 为 PV。维度 0 绑定当前层的已发布 KV 行数。每层发出 7 + 2 × 查询头数 条命令，运行时核对参数、所有权和命令进度。旧版四条聚合命令的时序估计未用于这个执行路径。
- 当前后端要求隐藏宽度、KV 宽度和 FFN 宽度均为 32 的倍数。KV 槽位容量取所有请求的最大 P + G上限 − 1，再向上对齐至偶数。按对齐后的向量、全部层的 BF16 投影权重和所有槽的 K/V 计算实际窗口占用。请求数不超过 65,536。主机工作区另做预算预检。
- ABI 2 在原有 7 个小端 32 位字段后增加 Decode 上限与 64 位窗口字节数。按 4 KiB 向上取整，窗口最多 32 GiB。gem5 从 2、4、8、16、32、64 GiB 中选择同时容纳两池的最小客体容量，或用 `--memory-gib` 指定。主机池与 PIM 池各占一半。新包将 PIM 操作数映射到 VA 64 GiB，门铃映射到 VA 128 GiB，避开堆增长区。物理地址分别为内存容量的一半和末端后一字节。ABI 1 保留 VA 0x50000000、64 MiB、单 Decode。已有低地址门铃包继续使用 VA 0x80000000。
- `memory-plan` 不装载权重，报告精确的 PIM 字节数、含暂存矩阵和余量的主机内存估计。布局包含 PIM 上的行主序权重和主机上的 VNNI2 副本。它不保证实验机有足够可用内存、磁盘或仿真时间。权重导入按块转换，NumPy 参考对大于 1 GiB 的权重使用只读映射和分块展开。输出捕获及参考模型的中间激活仍随请求规模增长。
- `--max-ticks` 调整 gem5 各模拟区间的上限，默认 1.5 × 10¹²。大模型仅权重装载与打包就可能超出默认值。独立[窗口测试](../tests/framework/check_pim_window.py)与[刷新回归](../tests/refresh/README.md)分别检查寻址、时序与容量。

```bash
bash scripts/ace.sh memory-plan --config models/qwen2.5-7b.json \
  --requests examples/framework/requests.json --slots 3 --decode-batch 2 --verify
python3 -B tests/framework/check_pim_window.py
```

该 7B 配置有 28 层，每层生成 63 条单向量命令。上述三槽、132 行容量的示例中，投影占 13,050,576,896 B，KV 占 22,708,224 B，输入与返回向量占 113,664 B。合计 13,073,398,784 B，对齐后为 13,073,399,808 B，客体预算 32 GiB。实验已验证编译、内存计划、稀疏大文件读取，以及窗口内 3584 × 18944 GEMV 的寻址与数值。另有[两槽真实 7B 整网主机记录](../tests/framework/qwen7b_host_result.json)。

## 4　验证记录

### 批量 Decode 与真实文本

在 `13950hx` 使用 38 项框架测试、5 项旧接口测试、C 队列及 23 项独立 gem5 窗口测试。窗口用例覆盖超过 4 GiB 的 QK/PV 偏移、32 GiB 最后一个有效地址、堆跨过 2 GiB、错误映射与越界。旧 ABI 1、低地址门铃的早期 ABI 2 和新包均可在相同 gem5 上执行。

| 用例 | 执行环境 | 轮数 | Prefill 块 | Decode 步 | 同轮的 Decode 步 | 逻辑命令 |
|---|---|---:|---:|---:|---:|---:|
| [四请求 Qwen2 合成模型](../tests/framework/batch_cross_result.json) | SDE 与 gem5 | 5 | 4 | 6 | 4 | 180 |
| [五请求两层 Llama 检查点](../tests/framework/llama_batch_result.json) | SDE 与 gem5 | 10 | 8 | 10 | 7 | 460 |
| [0.5B 两条对话](../tests/framework/qwen05_chat_result.json) | SDE | 3 | 2 | 2 | 1 | 1,680 |
| [0.5B 三条固定长度续写](../tests/framework/qwen05_batch_result.json) | SDE | 3 | 3 | 3 | 3 | 2,520 |

四请求用例中，交错与[串行](../tests/framework/batch_serial_result.json)两次 gem5、两种 SDE 以及逐请求独立运行的完整输出均逐字节一致。gem5 计得 147,456 条 MatrixOP、1,781,248 次 PIM MAC、384 个 rank 作业，四通道均无刷新逾期。交错与串行的在途窗口分别为 29,601,175 和 0 tick。五请求 Llama 用例覆盖 65、64、1、129、17 行，槽分配为 0、1、2、2、0，4 GiB 客体完成 660 个 rank 作业。

真实 0.5B 两组请求共生成 10 个 token。对话明确给出 ChatML 和 EOS，两个请求都在第二个输出 token 结束。固定长度续写使用原始文本，第三轮由 203 执行 Prefill，同时 202 与 201 各做一次 Decode。两组 SDE 串行与交错输出均逐字节一致。独立 NumPy 共比较了 1,519,360 个 logits 和 602,112 个有效 KV 元素，最大绝对误差均为 0。SDE 采用 ACEv1 指令仿真和软件 PIM 数值路径，未对 0.5B 进行整网 gem5 计时。

| 请求 | 独立 NumPy 全量校验 | Transformers FP32 贪心 ID | Transformers BF16 贪心 ID |
|---|---|---|---|
| [两条对话](../examples/framework/qwen_prompts.json) | [逐请求误差](../tests/framework/qwen05_chat_oracle.json) | [4/4](../tests/framework/qwen_reference.json) | [4/4](../tests/framework/qwen_reference_bf16.json) |
| [三条续写](../examples/framework/qwen_batch.json) | [逐请求误差](../tests/framework/qwen05_batch_oracle.json) | [6/6](../tests/framework/qwen_batch_reference.json) | [6/6](../tests/framework/qwen_batch_reference_bf16.json) |

对照[原始权重参考](../tests/framework/qwen_reference.py)时，仅要求生成 ID、停止条件和输入相同。原始模型和框架对算术问题 `2+2=? Answer with one digit.` 都输出了 `1`，答案错误。中文首都问题输出“北京”。原始文本续写不自动添加对话模板，最后一个短输入只生成一个占位符 token。复现模型行为不能证明回答质量。

**数值修正**　首次 0.5B 对话测试的最大 logits 和 KV 误差为 0.17865 与 0.09375，超过 0.01。单独替换 `expf` 无法消除误差。仅让独立参考使用与主机相同的 `sinf/cosf` 后全部误差消失。新包在主机对 RoPE 的幂、正弦和余弦用双精度求值后舍入到 FP32，旋转、累加及 BF16 存储规则保持不变。重测保留原独立数值算法和判据。旧实验驱动继续使用原单精度路径。

### 早期单 Decode 记录

2026 年 12 月 18 日，在 13950hx 上使用[五条变长请求](../examples/framework/requests.json)和两槽。提示分别为 65、64、1、129、17 个 token，输出分别为 5、3、1、4、2 个 token。每个模型共执行 14 轮、8 个 Prefill 块、10 步 Decode，4 轮配对，112 次编译计划回调，10 次按层发布完整前缀。两套模型均完成 15 个生成 token 的验证。

| 校验项 | [两层 Llama 本地检查点](../tests/framework/llama_result.json) | [两层 Qwen2 合成权重](../tests/framework/qwen_result.json) |
|---|---:|---:|
| 每层 Decode 命令数 | 23 | 15 |
| 实际提交命令数 | 460 | 300 |
| PIM 窗口占用，B | 923,904 | 726,528 |
| SDE 两种执行顺序及 gem5 完整结果 | 逐字节一致 | 逐字节一致 |
| 相对 NumPy 最大 logits 绝对误差 | 0 | 0.000789434 |
| 相对 NumPy 最大 KV 绝对误差 | 0 | 0.00390625 |
| 贪心 token 一致 | 15/15 | 15/15 |

Qwen2 的差异出现在请求 203。位置 34 的 RoPE 中，主机 `sinf(34.0f)` 与 NumPy 双精度正弦再转单精度相差一个 FP32 最低有效位。诊断时仅替换该角度的正弦值，全部误差归零。表中保留原始独立参考结果。Llama 检查点的训练来源和语言质量未经确认。

另外验证了三层、隐藏宽度 64、KV 宽度 32、最大位置 129 的合成模型，确认奇数层缓冲区、奇数位置上限和额外补齐行处理正确。SDE 串行与交错均通过。其他回归覆盖错序、空闲跳转、提前 EOS、单槽与三槽、无效 ID、权重截断、计划不一致和已编译文件被改动。

## 5　当前验收范围

[最新指南](FRAMEWORK_GUIDE.md)列出编译图、常驻请求、物理时钟回放、详细 PIM 模型和真实 7B 的运行方法与分层证据。[回放记录](TIMED_REPLAY.md)涵盖排队、前缀、解码取消和资源回收。现阶段仍限单条逻辑 GEMV 在途。详细时序参数需要独立硬件校准，尚未验证 NPU 后端和 7B 整网 ACE 或 gem5。本文数据用于框架验收，不支持吞吐、时延或加速比结论。
