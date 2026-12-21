# ACE Prefill 与 DDR DIMM-PIM Decode 跨请求推理

多核实验请先读[张量分片与 GQA 头并行](TENSOR_PREFILL.md)。其中包括单份权重、选择性复制、跨请求分层交错、四种网格及 Zig-Zag 消融的运行方法和验证范围。

**权重布局与分层调度**　[选择性复制实验](../experiments/placement/README.md)增加了 CPU 前缀复用、单份权重、奇偶层物理分组、跨请求错层和受预算约束的副本选择。下文未指定 `--placement` 的命令保留旧行为。

在 `13950hx` 的 `~/workspace/ACE-Compiler` 下执行。当前框架可以将 BF16 Qwen2 或 Llama 编译成模型包，复用同一份权重处理离线批次、按时间回放或常驻请求。验证目标是确认跨请求依赖、数值、KV 生命周期与设备命令一致。本轮保留固定的运行配置，未调优性能。

**微架构校验及性能基线**　参见[实验入口与计时方法](../experiments/calibration/README.md)和[当前结果表](../experiments/calibration/RESULTS.md)。性能基线使用单独的无张量捕获回放，下面的 `--verify` 用例用于功能检查。

## 1　先跑一条完整路径

实验机已配置编译器和模拟器。[一键回归](../scripts/check_framework.sh)重建编译器，运行 C 队列、Python、SDE、gem5、地址窗口和详细 PIM 测试。新实验使用独立目录，脚本拒绝覆盖已有模型和运行结果。

```bash
cd ~/workspace/ACE-Compiler
export ACE_TEST_LLAMA_MODEL="$HOME/workspace/ace-checkpoint-oracle.EOMovE/model"
bash scripts/check_framework.sh --gem5
```

2026 年 12 月 19 日的完整回归通过 61 项框架测试、5 项兼容性测试、23 项地址窗口检查、11 项详细 PIM 检查，另通过 C 队列、gem5 交错与串行对照和定时回放。两次独立构建得到相同的交错、串行结果文件。实验机上的本次记录位于 `build/complete.gd0VUPTk/final-regression.log` 和 `build/verify-framework.39p8KgT1/`。7B 复现单独执行，见第 4 节。

单独运行一个可追溯的例子时，先在该目录执行以下命令。已有 `build/ace-framework/tools/ace-opt/ace-opt` 可直接使用。

```bash
job="$(mktemp -d "$PWD/build/inference.XXXXXXXX")"
bash scripts/ace.sh build --config models/qwen-tiny-cross.json --out "$job/model"
bash scripts/ace.sh run --bundle "$job/model" --engine gem5 --pim-detail --verify \
  --requests examples/framework/batch.json --slots 3 --decode-batch 2 --out "$job/run"
bash scripts/ace.sh graph --bundle "$job/model" --result "$job/run/result.json" \
  --out "$job/run/graph.json"
bash scripts/ace.sh replay --bundle "$job/model" --engine host --slots 3 --decode-batch 2 \
  --requests examples/framework/arrivals.json --out "$job/replay"
```

查看 `$job/run/result.json` 中的 `execution` 和 `device`。四请求用例的第 2 轮应显示 42 做 Prefill、7 和 101 做 Decode。第 4 轮由 203 复用 7 释放的槽 1。在 `graph.json` 的 `slot_reuse` 中可以沿 `src`、`dst` 查看对应的 RELEASE → P_EMBED 边。回放的时间戳和分位数位于 `$job/replay/result.json`，语义详见[回放文档](TIMED_REPLAY.md)。

| 命令 | 用途 | 可选后端 |
|---|---|---|
| `build` | 读取 `--model` 的本地 BF16 safetensors 或按 `--config` 合成权重，生成包 | 一次构建三种客体 |
| `memory-plan` | 运行前估算 CPU 和 PIM 容量，可加 `--verify` 计入捕获缓冲区 | 无须权重 |
| `run` | 按 `arrival_epoch` 分批接纳，可用 `--verify` 比较完整 logits 和 KV | sde 默认，host、gem5 |
| `replay` | 按 `arrival_ns` 与可选 `cancel_ns` 重放，记录每个 token 的提交时间 | host 默认，sde、gem5 |
| `serve` | 实验机常驻，按接收时间提交与取消 | host 默认，sde |
| `graph` | 查看单请求静态图或完整运行的依赖和槽位 | 读取计划与记录 |

运行 `bash scripts/ace.sh 子命令 --help` 可查看各参数。旧版 ABI 1 和 ABI 2 的离线包可沿用原入口。主机运行和图检查需要带 `graph_version=1` 的新包。常驻和回放还需要 `stream_version=1`。

## 2　哪些依赖由框架保证

[模型导入](../python/ace_compiler/weights.py)检查维度、权重类型、分片和输出头。[MLIR Pass](../lib/Transforms/ACEHeteroPasses.cpp)输出七个投影的调度、逐头 Decode 命令与符号依赖。[编译入口](../python/ace_compiler/pipeline.py)核对模型形状、LLVM 回调和指令参数后，将同一计划写入 `plan.h` 与 `plan.json`。权重、计划、配置和可执行文件通过包摘要检查。完整格式与内存布局见[接口说明](INFERENCE_FRAMEWORK.md)。

1. [队列](../runtime/ace_queue.c)按 FIFO 接纳请求。每轮最多一块 64 行 Prefill，和一组从已就绪槽位轮转选出的 Decode。新请求无法在本轮消费自己的首个采样。
2. ACE 计算 Q、K、V、O、Gate、Up、Down。主机处理归一化、RoPE、因果注意力、残差与激活。跨块前缀仅暂存于主机。完整提示按层发布 KV 后生成首个 token。
3. CPU 通过门铃发出带地址的 BF16 GEMV、QK、PV。设备按 FP32 累加。每个 Decode 步每层有 7 + 2 × 查询头数 条命令。主机处理 softmax、非线性、词表投影及贪心采样。完整生成 G 个 token 对应 P + G − 1 行有效 KV。
4. `cross` 在独立 Prefill 推进期间保留对应 Decode 投影的在途命令。`serial` 在同轮内先完成 Decode 批次。两种模式共享槽位规则。按物理时间到达时，服务耗时可能影响后续轮次的接纳集合。
5. [图跟踪器](../runtime/ace_graph.c)根据[共同定义](../include/ace/Runtime/ace_graph.def)检查 41 种节点及 17 条跨层、跨步和资源规则。已接纳请求在 EOS、长度上限或取消后释放槽。等待时取消没有设备节点。主机算子仍由 C 代码执行，图用于约束和检查固定执行流程。

可直接编译单条请求的依赖图，无须导出真实权重。

```bash
bash scripts/ace.sh graph --config models/qwen2.5-7b.json --id 101 \
  --prompt-len 6 --generated 2 --out "$job/request-101.json"
```

该图有 3,229 个节点。`graph --bundle … --result …` 要求原运行目录中保留 `requests.json`，核对请求和包摘要、重演调度并检查事件数。展开图沿用目标设备标注，主机功能后端也显示目标 ACE/PIM 分工。节点 ID 按接纳顺序组织，指向依赖的 `deps` 和 `epoch` 分别表达数据依赖与调度轮次。同轮的不同请求没有人为的先后依赖。取消和随后的释放使用 `boundary_ns`。整图大小随层、头、分块与实际生成长度增长，仅在显式调用时展开。

## 3　常驻服务

以下命令在一个终端启动，首行打印地址，端口 0 由系统选择。服务只绑定 `127.0.0.1`。另一个终端在同一实验机调用。

```bash
bash scripts/ace.sh serve --bundle "$job/model" --engine host --slots 3 --decode-batch 2 \
  --capacity 128 --max-pending 16 --port 0 --out "$job/live"
```

第二个终端使用上面打印的地址设置 `url`，例如 `url=http://127.0.0.1:实际端口`。从仓库根目录提交请求。

```bash
curl -sS -H 'Content-Type: application/json' --data-binary @examples/framework/batch.json "$url/requests"
curl -sS "$url/requests/101"
curl -sS "$url/status"
curl -sS -X POST "$url/drain"
```

- `POST /requests` 接受单个 JSON 对象或数组。必须给出唯一非零 ID、`prompt` 或 `text`、`max_new_tokens`。文本需指定本地 `--tokenizer`。可选 `eos_token`，省略时按上限生成。由服务给整批加时间戳。队列已满返回 429，重复提交已有 ID 或排空后提交返回 409。
- `GET /requests/ID` 返回已有输出、已处理前缀、槽位和结束原因。运行期间可用 `curl -X DELETE "$url/requests/101"` 取消。已完成返回 409，未知 ID 返回 404。当前轮先提交，已到 EOS 或长度上限的自然完成优先。取消后保留已有 token。
- `POST /drain`、SIGINT 和 SIGTERM 停止新接纳，处理完存量请求，核对记录，保存 `requests.json` 和 `result.json` 后退出。非空请求记录可作为 `replay` 输入。时钟和服务速度变化时，重放的取消位置可能改变。
- [常驻会话](../python/ace_compiler/service.py)使用一个调度线程控制 [C 进程](../tools/ace-run/live.c)。`--capacity` 是每槽行数上限，`--max-pending` 只约束等待和活动请求数。审计日志与历史输出保留到排空，内存随会话长度增长。该接口适合有限实验，无鉴权，不对外网提供服务。

## 4　真实模型和验证记录

| 验证对象 | 已检查的内容 | 可复核记录 |
|---|---|---|
| Qwen2.5-7B 基础模型，28 层 | 两个 6-token 输入，共生成 3 个 token。主机交错和串行逐字节一致。456,192 个 logits 和 372,736 个 KV 元素相对 NumPy 最大绝对误差均为 0。原始权重 Transformers BF16 的 3 个贪心 ID 相同 | [主机](../tests/framework/qwen7b_host_result.json) · [逐项误差](../tests/framework/qwen7b_oracle.json) · [原始权重对照](../tests/framework/qwen7b_reference.json) |
| 同一 7B 包，常驻 host | 101 产生首个 token 后再提交 102，下一轮配对。两轮共 3,654 个图事件、1,764 条命令，输出分别为 `[19,11]` 和 `[103272]` | [常驻结果](../tests/framework/qwen7b_live_result.json) |
| 同一 7B 模型，第 0 层七个独立投影 | SDE 使用确定性稠密输入 64 行，3,145,728 个 FP32 结果最大误差为 0，32,768 个 V 缓存 BF16 值逐位匹配 | [内核报告](../tests/framework/qwen7b_seven_kernels.json) |
| Qwen2.5-0.5B-Instruct，24 层 | 三请求生成 6 个 token，5,283 个图事件、2,520 条命令。主机和 SDE 的交错、串行完整输出一致 | [主机](../tests/framework/qwen05_graph_host.json) · [SDE](../tests/framework/qwen05_graph_sde.json) |
| 两层 Qwen2 合成模型，gem5 O3 | 四请求五轮、三轮配对，180 条逻辑命令、384 个 rank 作业、1,224 次 bank 访问计数、2,488 次归约加法，20 次 KV 发布共 7,168 B。两种顺序与 SDE 完整输出一致 | [交错](../tests/framework/detail_cross_result.json) · [串行](../tests/framework/detail_serial_result.json) |
| 同一小模型，gem5 纳秒回放 | 六请求中三条自然完成，另三条分别在等待、64/65 行前缀、解码中取消。槽 0 被四条请求先后使用 | [回放记录](../tests/framework/replay_gem5_result.json) |

### 复现 7B

[本地权重对应的官方版本](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796)共 7,615,616,512 个参数。转换后的 BF16 文件占 15,231,233,024 B。下列脚本读取本地文件，不下载模型。它校验导出权重和输出摘要、比较两种主机执行顺序及 NumPy，再根据已保存的 Transformers 结果核对输入与贪心输出。最后一项 SDE 内核检查可通过省略 `--sde-kernels` 跳过。

```bash
model="$PWD/build/qwen7b-official.ymv05P5f/model"
job="$(mktemp -d "$PWD/build/check-7b.XXXXXXXX")"
bash scripts/check_qwen7b.sh "$model" "$job/check" --sde-kernels
# 独立重新加载原始分片并计算 Transformers 参考，需实验机上的 PyTorch 等依赖
PYTHONPATH="$PWD/build/qwen-reference.GbIbpbjH/pkgs" python3 -B tests/framework/qwen7b_reference.py \
  --model "$model" --bundle "$job/check/model" --compare "$job/check/host/result.json"
```

直接复用实验机上已验收的模型包，可跳过重建。以下片段通过 Python API 将两个请求分开提交，并核对常驻结果。

```bash
source scripts/framework_env.sh
model="$PWD/build/qwen7b-official.ymv05P5f/model"
verified="$PWD/build/complete.gd0VUPTk/seven-final"
job="$(mktemp -d "$PWD/build/resident-7b.XXXXXXXX")"
python3 -B - "$verified" "$model" "$job" <<'PY'
from pathlib import Path
import sys
from ace_compiler.framework import read
from ace_compiler.service import Session

root, model, out = map(Path, sys.argv[1:])
a, b = read(Path("tests/framework/qwen7b_requests.json"))
with Session(root / "model", out / "live", engine="host", slots=2, capacity=8,
             tokenizer=model / "tokenizer.json") as s:
    s.submit(a)
    s.step()
    s.submit(b)
    s.drain()
    live = s.run()
batch = read(root / "host/result.json")
assert [r["token_ids"] for r in live["requests"]] == [r["token_ids"] for r in batch["requests"]]
for key in ("commands", "paired_steps", "graph_events", "events", "decode_batches"):
    assert live["execution"][key] == batch["execution"][key]
print([r["text"] for r in live["requests"]])
PY
bash scripts/ace.sh graph --bundle "$verified/model" --result "$job/live/result.json" --out "$job/graph.json"
```

### 证据边界

- `host` 以 C 实现 BF16 配对与 FP32 累加，直接读行主序权重，不执行 ACE 指令。7B 仅覆盖两条短请求，未跑 28 层整网 SDE 或 gem5。SDE 使用 ACE 指令仿真和软件 PIM。两者的墙钟时间不能代表目标平台速度。
- 主路径固定 DDR5-4400 四通道，主机与 PIM 各两条，按 rank 仲裁。每通道两个 rank，每 rank 八个 bank group、32 个 bank。每次只有一条逻辑命令在途，批量 Decode 表示多请求轮转。gem5 的配对在途区间含主机指令，无法直接表示两个计算单元同时忙碌的周期数。
- [0014 详细时序模型](../third_party/gem5-patches/README.md)依据物理地址估算行和突发访问、树形归约与未缓存 KV 可见性。默认 16 路加法、每级 1 ns、额外发布延迟 20 ns。数值归约仍按顺序执行。没有逐 bank 命令队列或真实硬件校准。当前结果仅支持功能、调度和模型内部一致性判断。
