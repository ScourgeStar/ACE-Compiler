# 按纳秒到达与取消的跨请求回放

`replay` 在同一进程内加载一次权重，按时钟接纳有限的请求列表。队列、KV 槽和执行图与常驻服务共用 [C 会话接口](../include/ace/Runtime/ace_inference.h)。[回放器](../tools/ace-run/replay.c)直接驱动 Prefill 和 Decode，记录实际提交时刻。[Python 入口](../python/ace_compiler/replay.py)按时间戳重建 FIFO 接纳、轮转、释放和采样顺序，并核对执行计数。逐张量数值验证沿用 [`run --verify`](INFERENCE_FRAMEWORK.md)。

## 快速运行

在 `13950hx` 的 `~/workspace/ACE-Compiler` 下使用已构建的 `ace-opt`。如果已有 `manifest.json` 含 `stream_version=1` 的模型包，可以复用。

```bash
job="$(mktemp -d "$PWD/build/replay.XXXXXXXX")"
bash scripts/ace.sh build --config models/qwen-tiny-cross.json --out "$job/model"
bash scripts/ace.sh replay --bundle "$job/model" --requests examples/framework/arrivals.json \
  --slots 3 --decode-batch 2 --engine host --out "$job/host"
```

[示例](../examples/framework/arrivals.json)中的 `arrival_ns` 为从回放起点算起的非负整数纳秒。`cancel_ns` 也是相对于同一起点的时间，不能早于到达。省略或设为 `null` 表示不取消。请求按到达时刻排序，同刻保留输入顺序。每批最多 65,536 条，ID 是唯一非零 uint32。提示、输出上限、EOS 和可选本地分词器与 `run` 相同。`replay` 拒绝混入逻辑轮次 `arrival_epoch`。

## 计时与取消

- `host` 和 `sde` 读取 `CLOCK_MONOTONIC`，空闲时按绝对时刻唤醒。SDE 的时间包含指令模拟开销。两者用于功能和调度检查。
- `gem5` 在 O3 客体中读取 MMIO 时钟，每 1,000 ticks 为 1 ns。空闲期间持续轮询，实际等待计入 ROI。`m5_work_begin` 和 `m5_work_end` 只围住回放循环。权重加载、输入解析、轨迹缓冲区预分配、输出和日志均在区间外。计时包含调度、轮询和内存中的事件记录。`elapsed_ns` 取自 ROI 内两次读钟，通常略短于完整的 ROI。
- 每轮以同一次读钟决定到期的取消和到达。先释放被取消的活动槽，再接纳至多一个新提示。等待中取消的请求从未拥有槽。部分提示取消只丢弃已暂存前缀。解码中取消释放每层已发布的 KV。
- 已派发的整轮先提交，随后在下个边界检查取消。同一轮产出的 token 共享提交时刻，执行中收到取消仍会保留该轮 token。若本轮已达 EOS 或长度上限，按自然完成记录。`serial` 与 `cross` 采用同一规则，真实时长不同可能改变后续可接纳集合。

## 输出与指标

`requests.json` 保存归一化输入。`result.json` 中的 `requests` 逐条给出 `arrival_ns`、`admitted_ns`、`slot`、`prefilled`、`first_token_ns`、`token_ids`、`token_ns`、`cancel_ns`、`finish_ns` 和 `finish_reason`。未接纳或尚未输出时相应时间为 `null`。`finish_ns` 是自然完成的提交时刻或实际处理取消的边界时刻。`valid_kv` 记录曾发布的有效行数，未发布时为零。`execution.timed_events` 给出每轮起止时间、Prefill 请求和块长、全部 Decode 请求 ID。`<engine>-<policy>/` 下保留二进制输入输出、日志及设备侧原始记录。

`metrics` 的延迟分布只纳入自然完成的请求，以最近秩计算 p50、p95、p99，空分布保留 `count=0` 和空分位值。

| 字段 | 样本与单位 |
|---|---|
| `queue_ns` | 接纳时间减到达时间，包含槽位和 Prefill 等待 |
| `ttft_ns` | 首 token 提交时间减到达时间 |
| `itl_ns` | 汇集所有相邻 token 的提交时间差 |
| `tpot_ns` | 对至少两个 token 的请求，每条取一次平均间隔 |
| `e2e_ns` | 完成时间减到达时间 |
| `output_tokens_per_s` | 所有已提交 token 数除以观测秒数，包括取消前的输出 |
| `completed_per_s` | 自然完成请求数除以观测秒数，观测期包括空闲时间 |

## 同一条轨迹验证三种取消

以下命令基于快速运行中的 `$job`，生成[留存报告](../tests/framework/replay_gem5_result.json)所用输入。详细物理时序模型尚待硬件校准。该小模型实验验证边界语义、命令和计数一致性，不能用于推断真实部署吞吐。

```bash
python3 - "$job/mixed.json" <<'PY'
import json, sys
from pathlib import Path

rows = json.loads(Path("examples/framework/arrivals.json").read_text())
rows[0].update(arrival_ns=100, cancel_ns=4_600_000)
rows[2].update(arrival_ns=3_700_000)
rows[4].update(arrival_ns=7_400_000)
rows.insert(0, dict(id=73, arrival_ns=0, cancel_ns=1, prompt=[5]*65, max_new_tokens=4))
Path(sys.argv[1]).write_text(json.dumps(rows))
PY
bash scripts/ace.sh replay --bundle "$job/model" --requests "$job/mixed.json" \
  --engine gem5 --pim-detail --slots 3 --decode-batch 2 --out "$job/mixed"
```

留存的 O3 运行完成 3 条、取消 3 条，共 6 轮、8 个 token。绝对时间会随客体和模拟配置变化。

| 请求 | 观测结果 |
|---|---|
| 73 | 65 行提示处理到第 64 行后取消，未发布 KV，槽 0 交给 101 |
| 9 | 等待时取消，未接纳，未执行任何块 |
| 101 | 第 2 轮与 7 的 Prefill 配对。4,600,000 ns 收到取消，5,261,498 ns 提交第二个 token，5,262,157 ns 处理取消，保留 `[137, 53]` |
| 42、7 | 42 复用槽 0，第 4 轮两者共同 Decode 并完成 |
| 203 | 队列空闲后于 7,400,017 ns 接纳，再次使用槽 0 |

该次实验使用 2 GHz O3、2 GiB DDR5、4 通道，前两通道供主机，后两通道供 DIMM-PIM。每通道 2 ranks，每 rank 4 器件、8 个 bank groups、32 banks。BF16 输入、FP32 累加，按 rank 分派。120 条逻辑命令产生 256 个 rank 作业，最长不可抢占区间 743,554 ticks。两个 PIM 通道各占用 DQ 3,266,048 ticks，各传输 43,680 B，CA 命令分别为 833、812，刷新截止违例均为零。16 次 KV 可见性确认覆盖 6,144 B，每次 20 ns。原始 `stats.txt` 与 `config.ini` 位于 `gem5-cross/gem5/`。详情见 [gem5 补丁说明](../third_party/gem5-patches/README.md)。
