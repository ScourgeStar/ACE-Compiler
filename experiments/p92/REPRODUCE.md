# P92 复现与审计

在仓库根目录运行。离线核验适用于 x86-64 Linux、Python 3.11 及以上、GCC 和 G++。原始归档只交付给课题组，含 Linux 可执行文件及实验路径。请仅对可信来源的归档使用 `--raw`。公开仓库含协议、编译后的画像、预测与汇总记录。

### 课题组交接包

已检出 P92 研究分支可以直接进入第 1 节。若使用本地交接包，`COMMIT.txt` 给出版本，`P92.bundle` 保留提交及合并历史，`P92.patch` 是相对 P91 的累计差异。下面的命令从含 P91 基线的仓库新建独立工作树，不改变原分支。`pkg` 为交接包绝对路径，`repo` 为已有仓库路径。

```bash
(cd "$pkg" && sha256sum -c SHA256SUMS)
git -C "$repo" cat-file -e 699921482ae9e9d1229370a83d12d72b9ed6009a^{commit}
git -C "$repo" bundle verify "$pkg/P92.bundle"
git -C "$repo" fetch --no-tags "$pkg/P92.bundle" refs/heads/research/p92-joint-kernel-schedule
test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$(cat "$pkg/COMMIT.txt")"
base=$(mktemp -d)
git -C "$repo" worktree add --detach "$base/p92" FETCH_HEAD
cd "$base/p92"
```

## 1　先复核已有结论

```bash
bash scripts/check_p92.sh
```

这条命令用冻结的两份 C 画像编译主机选择器，检查同一组参数下 C11 与 C++20 的决定、预算端点、回退和门控资格。随后核对六个对象的代码摘要、校准系数、功能摘要与计数，重放已有的 P91 决策，并从同一窗口的两份 P92 记录重算净差与 FFN 重叠外界。当前 `transfer_improved: false` 是保留下来的负结果，命令成功退出表示复核通过。区间计算另外用已知交集的构造样例核对。可用 `python3 -B experiments/p92/diagnose.py` 单独打印[事后核算](results/diagnosis.json)。无需 MLIR、模型权重、SDE 或 gem5。输出中的 `raw_checked: false` 表示只使用了随仓库提供的证据。

持有配套原始数据包时，在新目录解压。下面的 `pkg` 指向交接包目录，未设置时在当前目录寻找压缩包。

```bash
a=$(mktemp -d)
tar -xzf "${pkg:-.}/P92-raw.tar.gz" -C "$a"
bash scripts/check_p92.sh --raw "$a/raw"
```

`--raw` 会读取 P91 的 24 条历史记录并只用 031–042 重建校准文件。它从 P92 合成配置恢复单层权重，在临时目录核对内容摘要，检查已链接函数、SDE 逐元素记录、原始请求、跨请求与串行输出、运行日志、参考结果、队列顺序及 O3 的首段统计。校验期间会调用归档中的 `ace-joint-probe`。建议保留至少 1 GiB 可写临时空间。该操作不重新运行 SDE 或 gem5。

对单层原始输出重新做独立的 NumPy 数值计算可执行下列命令。它直接读取 P92 结果包，计算时间不计入性能数据。

```bash
r="$a/raw"
w=$(mktemp -d)
export PYTHONPATH="$PWD/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B - "$r/nz01" "$w/weights.bin" <<'PY'
from pathlib import Path
import sys
from ace_compiler.framework import digest, read, require
from ace_compiler.weights import prepare_weights
b, dst = map(Path, sys.argv[1:])
prepare_weights(read(b/"config.json"), None, dst)
require(digest(dst) == read(b/"manifest.json")["sha256"]["weights.bin"], "weight mismatch")
PY
for case in e0-tf switch-batch; do
    python3 -B tests/framework/oracle_hybrid.py --config "$r/nz01/config.json" \
        --weights "$w/weights.bin" --actual "$r/$case/sde-cross/actual.bin" \
        --tensor-parallel 4 --ffn-tensor-parallel 8
done
```

E0 的 TF、TFP 及其两个串行对照捕获完全相同，重算一份即可。切换请求包含一个额外的有效行数为 1 的第三块，单独重算。保留分片和未分片两种累加次序的结果。

### 重建与原始产物的差异

[工程验证记录](results/validation.json)中有两组模型包的干净重建结果。12 个投影目标文件、12 份优化后的 MLIR、模型对象、计划、两套画像与选择器探针逐字节相同。实际计时驱动 `qwen7b-tp-gem5` 也逐字节相同。两套通用程序的 `ace-host` 各有 112 个报错行号立即数变化，`ace-sde` 和 `ace-gem5` 各有 124 个。这些差异均位于 `runtime/ace_inference.c` 的 `REQUIRE` 和 `MATRIX` 宏调用处。去掉这些行号和 GNU 构建标识的差异后，其余字节一致。原件和重建文件均保留。独立的 `projection-sde` 检查程序还包含 C 断言的绝对源码路径。复用同一套重建对象，只分别指定原始和新源码路径后，两份检查程序均能逐字节复现。

六组请求具有相同的决策日志、数值参考、命令数和 token。批处理捕获逐字节一致。到达重放的原始输出包含实际主机时刻，比较时排除时间字段、派生统计及相应摘要，保留调度和请求内容。下面的命令使用原始包内的重建副本，需 GNU `objdump`，不再编译或计时。

```bash
set -o pipefail
v="$a/raw/verification"
python3 -B "$v/compare_elf.py" "$a/raw" "$v/rebuilt" "$v/rebuilt/qwen7b-tp-gem5" | cmp - "$v/elf-diff.json"
python3 -B "$v/summarize.py" | cmp - experiments/p92/results/validation.json
```

在原 GCC 环境核对两次链接及断言路径时运行下列命令。此步骤仅重新链接投影检查程序。

```bash
bash "$v/relink_probe.sh" | cmp - "$v/relink_probe.out"
```

## 2　在实验机重建功能链

实验使用 hepout 集群，在 Slurm 分配的计算节点内执行。下列命令需要 SDK、LLVM ACEv1 后端、Intel SDE 和 NumPy。仓库脚本 `scripts/framework_env.sh` 负责已有主机的工具位置。若要迁移工具链，请先核对 [环境记录](results/environment.json)。更换生成代码后若目标文件的 `.text` 与校准签名不符，联合构建会失败。不要绕过校验复用旧系数。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=$(mktemp -d)/p92
bash scripts/check_p92.sh --sde "$r"
```

`--sde` 要求一个不存在的目录。它会构建编译器、生成可复现的输入和两个模型包，运行六种请求配置，在两套三档内核上逐元素比对，并核对输出和日志。功能输出与计时输出分开放置。

| 路径 | 内容 |
|---|---|
| `inputs/` | 7B 宽度单层配置、E0、切换请求和带取消的到达流 |
| `nz01/` | 非零 BF16 单层，词表 256，上下文上限 512 |
| `t02/` | 7B 宽度 28 层计时包，只有零权重占位符 |
| `e0-tf/`、`e0-tfp/` | 固定内核后按窗口选动作，另有串行和 NumPy 对照 |
| `e0-seq/`、`e0-budget/` | 分步决策与 1 微秒不可行回退 |
| `switch-batch/`、`switch-replay/` | 批执行与相同请求的到达重放，重放另含一个到达即取消的请求 |
| `objects/` | 按 M16、M32、M64 和分片检验七种投影及两个融合入口 |
| `7b_nonzero_correctness.json`、`objects.json`、`explain.json` | 由当前运行重建的功能、投影与预估记录 |

常用的单步检查可以单独运行。

```bash
python3 -B -m ace_compiler joint-plan --bundle "$r/t02" --rows 13 --pos 64 \
    --prefill-layers 4 --decode-layers 28 --kv-before 1024 1536
python3 -B -m ace_compiler verify-tensor --bundle "$r/nz01" --result "$r/switch-replay/result.json"
python3 -B -m ace_compiler graph --bundle "$r/nz01" --result "$r/switch-replay/result.json" \
    --out "$r/new-graph.json"
python3 -B experiments/p92/verify_stage1.py "$r" "$r/nz01" "$r/t02"
python3 -B tests/framework/check_tensor_objects.py --bundle "$r/t02" --out "$r/objects" --audit
```

`joint-plan` 的 `--kv-before` 是每个 Decode 请求执行本步**之前**的长度。运行时的 `kv_sum` 包含本步每个请求追加的一个 token。可用 `--decode-budget-us 50000` 查询保护条件。零预算为不设限制。所有正整数区间由同一个 C 入口在预测完成时间边界上求值。

## 3　按需重放旧控制组

```bash
export PYTHONPATH="$PWD/python"
wave="$a/raw/p91"
python3 -B experiments/p92/calibrate.py "$wave" | cmp - python/ace_compiler/p92_calibration.json
python3 -B experiments/p92/replay_controls.py "$a/raw/t02" "$wave" | cmp - experiments/p92/results/controls.json
```

P91 的 `cases_manifest.json`、`results`、`runs` 或 `runs_6h` 的匹配记录及 TF/TFP 的目标文件和计划均包含在原始包中。按同一用例的实际 ROI 确定唯一的已完成目录。已有 4P28D 历史动作只有 TFP，未实测的组合保留为空。

## 4　只有重做同一计时时才启动 O3

使用 `--sde` 新建的 `r`，在原始记录之外运行。环境需要可执行的 `../gem5/build/X86/gem5.fast` 和对应补丁。单个进程模拟九个核心。请按实际主机内存和作业系统分配资源。

```bash
source scripts/framework_env.sh
python3 -B scripts/check_gem5_sources.py
python3 -B experiments/p92/transfer.py freeze "$r/o3" "$r/t02" "$r/nz01" \
    "$r/e0-tf/result.json" "$r/e0-tfp/result.json"
python3 -B experiments/p92/transfer.py run "$r/o3" joint
python3 -B experiments/p92/transfer.py run "$r/o3" sequential
python3 -B experiments/p92/collect.py "$r/o3" > "$r/transfer.json"
```

先核对新 `freeze.json` 的候选、输入、指令工作量、映射与历史记录。新的 Git 提交号、重编译路径和工具链可能使文件摘要变化。历史计时程序源版本为 `9bebd7c9e552f89e4d12a9ef1cdb49a49b16523b`，生成的原始 ELF 和当时的冻结文件随本地包保留。传输脚本拒绝覆盖已有目录，拒绝两个主策略选择相同的计时，也会在保护条件出现分歧时停止。未对 50 ms 保护条件重复仿真。

两条 `run` 命令可在冻结后用不同作业运行。`collect.py` 在两者完成后读取 `launch.json`、`config.ini`、`summary.json`、`guest.bin` 和首次 ROI 的 `stats.txt`。总时间取 `simTicks / 10^6` 微秒，两个工作线程的结束时刻相对 WORKBEGIN 后的首次读钟。对原始包可直接运行 `python3 -B experiments/p92/collect.py "$a/raw/o3"`。

## 5　通用回归

```bash
bash scripts/check_framework.sh --offline
bash scripts/check_framework.sh
bash scripts/check_tensor.sh --sde
```

完整框架和张量脚本都会构建同一编译目录，按顺序运行。默认框架回归跳过单独开启的仿真、检查点和特定环境用例。测试的适用范围见[项目清单](../../docs/PROJECT_CHECKLIST.md)。
