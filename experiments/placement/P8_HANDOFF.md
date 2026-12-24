# P8 跨请求流水线与性能优化交接

**论文主线**是共享 DDR 上的跨请求 Prefill–Decode 异构流水线。ACE 执行一个请求的 Prefill，专用 CPU 线程为另一组已就绪请求向 DIMM-PIM 下发 Decode 命令。以同一工作量、相同硬件预算下的一轮完成时间评价调度收益，随后用留出服务窗口验证对达标率的影响。

**Antigravity 可以从缩宽模型的两个减速案例开始。** 框架基线为 `research/p8-calibration`，测量代码提交 `f685426`。性能工作树为 `feat/p8-performance`。实验机的两份工作树分别位于 `~/workspace/ACE-Compiler-p8` 和 `~/workspace/ACE-Compiler-p8-opt`。前者保存基线和原始回执，后者用于修改与重建。不要在正在采集的工作树里改编译依赖。

## 第一项性能任务

固定 BF16、FP32 累加、9 个模拟 O3 核、注意力 TP4、FFN TP8、共享单份权重与单行缓冲。先比较下表中的 `basic` 与 `aware`，再看两者相对串行的净收益。[完整 20 次原始核验结果](p8_smoke.json)包含各臂阶段计时、DDR 计数、KV 发布及客体摘要。

| H128 探针 | Prefill / Decode 层数 | 有效行 / 填充行 | 各请求输入 KV | 串行 µs | 立即并行 µs | 门控 µs | 门控等待 µs |
|---|---|---|---|---:|---:|---:|---:|
| boundary | 4 / 28 | 17 / 32 | 16, 22 | 1009.498 | 664.238 | 812.498 | 156.539 |
| full | 4 / 28 | 64 / 64 | 22, 22 | 1385.094 | 759.599 | 1031.080 | 364.579 |
| off | 4 / 28 | 17 / 32 | 16, 22 | 937.065 | 659.844 | 661.905 | 0 |
| odd | 3 / 3 | 13 / 16 | 8, 21, 32 | 369.798 | 254.410 | 251.041 | 122.037 |

在 boundary 中，门控把主机阻塞检查次数从 61,819 降到 20,955，Prefill 从 389.120 µs 降到 369.584 µs，同一轮 Decode 却从 658.484 µs 增至 806.617 µs。净时延增加 22.32%。full 同样出现 35.74% 的减速。off 不触发门控，两个并行入口相差约 0.31%。odd 的小幅收益需要重复对照。每个输入仅一次测量，四组是功能与计时诊断，不能转写为 7B 结果。

建议先在命令边界区分等待、已提交未完成的 PIM 工作、最后一次放行后的 Decode 尾段。检查当前门控是否让 Decode 落到关键路径。优先尝试减少无收益等待，在相同位置门槛内改变释放时机，保留立即并行作为对照。每个候选版本单独更改一个机制，带回所有正负例和原始数据。等待时间可能和已在执行的工作重叠，不能从 ROI 直接扣除。

| 代码入口 | 职责 |
|---|---|
| [ace_tensor.c](../../runtime/ace_tensor.c) | Prefill 线程 0 在本地注意力阶段开关窗口 |
| [ace_decode_progress.c](../../runtime/ace_decode_progress.c) | Decode 在可安全发命令的边界检查门控 |
| [ace_inference.c](../../runtime/ace_inference.c) | 正式队列、层切片、最后一层放行和请求归属 |
| [qwen7b_tp_driver.c](qwen7b_tp_driver.c) | 独立计时探针。若改变正式运行时的释放逻辑，须同步探针并说明 |
| [ace_phase.h](../../include/ace/Runtime/ace_phase.h) | 冻结的 P7 自动门槛，与 Python 执行图独立对照 |

如需改变位置门槛、命令合并、硬件时序或计算量，另建版本化实验并扩展工作量验证，保留本轮冻结文件。模型不能按见过的 C 组结果回调。优化后的提交应附源码提交号、编译器与客体摘要、验证命令、比较报告、失败尝试和退化形状。

## 性能工作树的最短复现路径

从性能工作树根目录运行。便携测试无需远程工具链。实验机中 `--sde` 会重建编译器并验证生产队列和缩宽驱动。`--o3` 还会执行一次 20 臂缩宽仿真、复核原始文件，并与冻结缩宽结果配对。每次写到新的 `build/p8-check.*` 目录。使用 `--o3` 时已包含前两步。

```bash
cd ~/workspace/ACE-Compiler-p8-opt
bash scripts/check_p8.sh
JOBS=2 bash scripts/check_p8.sh --sde
JOBS=2 P8_JOBS=4 bash scripts/check_p8.sh --o3
```

实验主机为 8P + 16E。P8 按允许的 CPU 集合、物理核和可用内存决定并发，一个物理核只分配一个模拟器进程。默认预留 4 GiB，启动预算按 7B 每进程 1024 MiB、缩宽每进程 600 MiB 估算。此估算基于零权重延迟分配，不适用于真权重。不同工作树的进程池互相独立，先查看 `ps -C gem5.fast -o pid,psr,etime,rss` 和 `free -h`。基线占满物理核时先做开发和 SDE，待空闲后再运行候选 O3。可用 `--jobs` 或外层 CPU 亲和性限制并发。

要在同一个新目录里逐步验证，先加载工具链。下列命令展示独立工作树中的缩宽流程，假设已构建 `build/ace-framework/tools/ace-opt/ace-opt`。

```bash
source scripts/framework_env.sh
p=experiments/placement
work=$(mktemp -d "$PWD/build/candidate.XXXXXXXX")
python3 -B "$p/p8_fixture.py" tiny "$work/tiny"
python3 -B "$p/p8_fixture.py" sde "$work/tiny"
python3 -B "$p/bench_p8.py" "$work/tiny" --stage smoke --jobs 4
python3 -B "$p/p8_collect.py" "$work/tiny" --stage smoke \
  --against ../ACE-Compiler-p8/build/p8tiny --out "$work/comparison.json"
```

若修改了编译器二进制，可加 `--compiler-change`，此选项只允许 ace-opt 摘要变化。重验差分报告时保留相同的 `--against` 或 `--baseline-report` 与编译器选项，把 `--out` 换为 `--check`。复核已完成目录不会重跑仿真。若程序中断，请先检查 attempt 目录中的日志。显式 `--retry` 会保留未完成目录并另起一次，新旧成功记录不得混用。

## 7B 校准与结果边界

同一 guest ELF 在每一组输入上运行五臂。独立 Prefill 和独立 Decode 测成本。串行先 Decode 后 Prefill，三个联合臂的矩阵指令、PIM 命令、MAC、KV 可见字节、突发读取与一致性工作量必须匹配。程序在 32 GiB 客体上为 28 层使用独立的投影权重地址及 16 GiB PIM 窗口。每一轮传递真实有效行数、Prefill 起止层、从第 0 层开始的 Decode 深度和逐请求 KV。为了隔离层主体，使用零投影权重，省略采样、输出头和连续排队。独立层窗口从指定位置初始化，未还原先前服务轮次的缓存历史。

| 阶段 | 内容 | 运行数 | 目的 |
|---|---|---:|---|
| A | M64 B2，pos448 KV1280 和 pos960 KV4032，各测 2P2D、2P14D、4P28D | 30 | 层数外推、并行效率迁移、方向和后悔成本 |
| B | pos64/128、等均值同长与异长 KV、单请求 Decode | 25 | 门控阈值、批宽和长度分布诊断 |
| C | 交换上下文组合、17/32 实际行和无校准的 B3 | 25 | 冻结策略后的保留验证 |

P 与 D 分别表示该窗口执行的 Prefill 和 Decode 层数。层内独立请求组数固定为 1。2P2D 与 P7 的客体容量、内存布局及程序入口不同，只检查迁移。B 的同长与异长例具有相同均值，最大 KV 不同会改变行距和末行突发。结果反映组合效应，单独研究长度方差还需固定行距和奇偶性。阶段 C 是形状留出测试，新的服务时间区间仍需另选。

P7.1 的[预测](p8_predictions.json)在采集前冻结，M、pos、B 和 KV 匹配不代表层深和有效行数匹配。4P28D 的 A 组预估门控节省 27.498 和 4.231 ms，属于待验证假设。分析保留负收益，给出实测与预测差、用实测独立阶段替换后的重叠误差、错误选择的代价和缺失项。未覆盖输入只作观测，不参与预测精度统计。

在候选工作树中，7B 仅在需要时另建目录。先查看任务列表，再按空闲资源运行。基线已采集的任务无需在同一目录重复启动。

```bash
source scripts/framework_env.sh
p=experiments/placement
work=$(mktemp -d "$PWD/build/p8-candidate.XXXXXXXX")
python3 -B "$p/p8_fixture.py" 7b "$work/7b"
python3 -B "$p/bench_p8.py" "$work/7b" --stage A --plan
python3 -B "$p/bench_p8.py" "$work/7b" --stage A --cases moderate long --jobs 8
python3 -B "$p/p8_collect.py" "$work/7b" --stage A --partial --out "$work/first.json"
python3 -B "$p/bench_p8.py" "$work/7b" --stage A --jobs 24
python3 -B "$p/p8_collect.py" "$work/7b" --stage A \
  --against ../ACE-Compiler-p8/build/p8b --out "$work/A-comparison.json"
```

### 基线运行与核验

实验机 `~/workspace/ACE-Compiler-p8` 的 `build/p8b` 为 A 组采集目录。`build/p8a.log` 记录调度，`build/p8a-reports/snapshot-*.json` 是阶段进度。单个回执表示程序正常退出，只有核验原始计数后才进入结果。后台 `scripts/follow_p8.sh` 在采集锁释放后检查全部 30 个任务，完整结果文件为 `build/p8a-reports/complete.json`，核验退出码在 `build/p8a-audit.exit`。中断时保留快照，不把空缺补为成功。

```bash
cd ~/workspace/ACE-Compiler-p8
source scripts/framework_env.sh
python3 -B experiments/placement/p8_collect.py build/p8b --stage A --partial
python3 -B experiments/placement/p8_collect.py build/p8tiny --stage smoke \
  --check experiments/placement/p8_smoke.json
```

首轮构建时源码树基于 `2ecaabc`，P8 驱动尚未提交。旧来源记录的 dirty 字段只检查编译器、运行时、工具与模拟器源码树，未覆盖实验驱动。请核对驱动、脚本、输入、工具和 ELF 摘要，使用 `f685426` 的代码复建。缩宽探针的五臂计时与真实生产队列的 SDE 数值检查是两项独立证据，均不能证明 7B 整机吞吐。

在独立的 `f685426` 工作树复建后，两个规模的输入、来源文件摘要、工具及客体均与采集版本一致。ace-opt、H128 和 7B 层主体 ELF 的 SHA-256 前 12 位分别为 `19c368c3419b`、`cf5ffa4d5edd`、`8ed04cdcf57a`。独立工作树的 GCC 首两次构建在不同 C++ 文件上出现内部错误，单任务重试通过，未确定根因。仿真继续使用原始构建。若再次报错，请记录失败位置，检查硬件日志并核对重建摘要，不要用失败或不完整产物替换已测结果。

### 交接时的验收记录

- `check_p8.sh --sde` 通过 20 项测试，另完成 4 个缩宽输入的五臂功能运行和 9 项非法输入检查。真实队列采用非零合成权重，按 TP4/FFN8 归约次序对照 NumPy。三请求案例共 35 轮，索引 28 的唯一门控窗口执行 4 层 Prefill 和 28 层 Decode，输入 KV 为 [16,22]。两条 Decode 请求各提前一个 Token 退休后，门控次数降为零。原 P6 数值与分批兼容性测试另通过 4 项。
- 实验机 `build/p8tiny` 的 20 份 O3 记录已逐一核对，无刷新违约。P8 的 7B 长短上下文 2P2D 对照中，独立 Decode 两臂的 ROI 分别为 5,031.6515 和 3,315.905 µs。它们仅覆盖两层 Decode，不能据此确认 4P28D 的门控收益。A 组以最终完整报告为准。
