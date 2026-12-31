# 复现配对 GQA 的编译、执行与计时

所有命令从仓库根目录执行。仅复查 [结果](README.md) 时使用第一节即可。后续各节涉及重新生成程序和较长时间的仿真。

## 一　从原始记录复算

将组内交付的 `P96-evidence.zip` 路径设为 `EVIDENCE`。大文件与源代码分开保存。[索引](results/archive.json)固定整包 SHA-256、文件数、各程序对应的源码版本和作业号。使用 Python 3.11 或更新版本。

```bash
python3 -B experiments/p96/verify_archive.py "$EVIDENCE"
```

默认只依赖 Python 标准库。在临时目录中复原确定性合成权重，校验 ELF 函数、两种目标的编译产物、实际输出、执行图、逐核计数，以及每条运行的硬件与原始 ROI。它不会执行压缩包中的程序。需要在新环境下复算两种归约的数值差异时，使用与记录兼容的 NumPy 和 BLAS，并将 BLAS 线程数固定为 1。不同 BLAS 实现可能产生不同末位。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1
python3 -B experiments/p96/verify_archive.py "$EVIDENCE" --numerics
```

`locked/` 包含 3 条原标定和 12 条新评估。`controls/` 包含同硬件的 3 条 B0。`cache/` 包含 M64 的两套程序和四次计时。`pipeline/` 和 `validation/` 包含双目标重建及 9 条 SDE 校验记录。`nonzero/`、`qwen_layer/` 和 `streams/` 是普通模型入口的独立记录。原始命令保留了测量时的绝对路径，核验只在记录间比对它们。`logs/` 中的脚本和日志用于追溯，不要求在原路径重建运行目录。

## 二　普通模型入口

hepout 使用仓库的环境脚本、MLIR 22、支持 ACEv1 的 LLVM 24、Intel SDE 和带协同优化补丁的 gem5。编译和模拟命令在分配的计算节点运行。示例使用新目录，避免覆盖其他运行。

```bash
set -eo pipefail
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
export ACE_OPT="$ACE_COMPILER_BUILD_DIR/tools/ace-opt/ace-opt"
export P95_GEM5_ROOT="$ACE_WORKSPACE/gem5-p94-carbon"
export P95_GEM5="$P95_GEM5_ROOT/build/X86/gem5.fast"
python3 -B scripts/check_gem5_sources.py --gem5 "$P95_GEM5_ROOT" --coopt
bash scripts/build_ace_compiler.sh
base=$(mktemp -d "$ACE_WORKSPACE/p96-reproduction.XXXXXXXX")
p=experiments/p96

python3 -B -m ace_compiler tensor-plan --config models/qwen2.5-7b.json \
  --tensor-parallel 8 --valid-rows 64
python3 -B -m ace_compiler tensor-plan --config models/qwen2.5-7b.json \
  --paired-gqa-tp8 --valid-rows 64 --l2-streaming-policy lru
```

上面两条只规划，不导出 7B 权重。检查 `buckets[0].projections.gate_up_swiglu.k_block`。目标流式策略对应 3584，LRU 对应 1792。

[verify_model.py](verify_model.py) 通过普通 Python API 构建双层非零模型，并生成输入文件。仅核查 SDE 时可以省略 `--simulator`。带此参数会额外在 gem5 执行两请求子集，并在 SDE 重放相同子集。

```bash
src="$base/nonzero"
python3 -B "$p/verify_model.py" --ace-opt "$ACE_OPT" --out "$src" --simulator "$P95_GEM5"
python3 -B -m ace_compiler verify-tensor --bundle "$src/bundle" --result "$src/forced/result.json"
python3 -B -m ace_compiler graph --bundle "$src/bundle" --result "$src/forced/result.json" \
  --out "$base/graph.json"
```

同样的输入可以经命令行独立构建。`--config` 生成合成权重，`--model` 接受本地受支持的 BF16 权重目录。`--timing-only` 仅用于计时，运行时必须配合 `--fast-zero-weights`，无法用于数值验收。

```bash
python3 -B -m ace_compiler memory-plan --config "$src/config.json" --requests "$src/requests.json" \
  --placement shared --fast-runtime --tensor-parallel 8 --decode-batch 2 --verify
python3 -B -m ace_compiler build --config "$src/config.json" --ace-opt "$ACE_OPT" \
  --placement shared --fast-runtime --tensor-parallel 8 --out "$base/bundle"
python3 -B -m ace_compiler run --bundle "$base/bundle" --requests "$src/requests.json" \
  --decode-batch 2 --engine sde --verify --out "$base/cross"
python3 -B -m ace_compiler verify-tensor --bundle "$base/bundle" --result "$base/cross/result.json"
```

使用 `--engine gem5 --simulator "$P95_GEM5"` 时，普通入口从目标补齐核数、私有 L2、PIM 细节、量子分母、缓存一致性与 L2 策略。`replay` 使用带 `arrival_ns` 的请求，`serve` 启动本地常驻进程。两者在 SDE 上使用时显式传 `--engine sde`。完整功能检查见 [test_p96_paired_gqa.py](../../tests/framework/test_p96_paired_gqa.py)。

```bash
python3 -B -m unittest discover -s tests/framework -p 'test_p96_paired_gqa.py' -v
ACE_TEST_FRAMEWORK=1 python3 -B -m unittest discover -s tests/framework -p 'test_*.py' -v
```

## 三　按原参数重建专用计时程序

延用第二节的环境变量。原实验在同一套硬件上使用 P95 的三条独立 `1P7D` 标定，由 `finalize-calib` 重新提取参数。没有重新测标定，也没有把原 `4P28D` 或 `4P14D` 的结果带入新评估。在原测量工具链上，以下步骤用于重建该参数版本。先按第一节核实整包。

```bash
driver=experiments/p94/run_p95_unified_eval.py
work="$base/measure"
python3 -m zipfile -e "$EVIDENCE" "$base/archive"
mkdir "$work"
cp -a "$base/archive/locked/"{calib_cases.json,calib_runs,bundle_init} "$work/"
python3 -B "$driver" finalize-calib --work-dir "$work" --ace-opt "$ACE_OPT" \
  --gem5 "$P95_GEM5" --workers 3
cmp "$base/archive/locked/bundle_frozen/ace-p94-gem5" "$work/bundle_frozen/ace-p94-gem5"
python3 -B "$driver" verify-p0-p1a --work-dir "$base/validation" \
  --ace-opt "$ACE_OPT" --sde64 "$ACE_SDE" --workers 3
python3 -B "$p/verify_pipeline.py" --work-dir "$work" --validation-dir "$base/validation" \
  --ace-opt "$ACE_OPT" --out "$base/pipeline"
python3 -B "$p/verify_model.py" --ace-opt "$ACE_OPT" --out "$base/qwen_layer" \
  --qwen-layer "$work/bundle_frozen"
```

若无旧标定或要独立重新标定，改用下面这段创建全新的 `work`，此路径可独立于证据包运行。新参数可能改变可执行文件，以新记录为准。每条 `sbatch --wait` 等上一阶段成功后再继续。需要使用可访问相同目录的 Slurm 节点。

```bash
driver=experiments/p94/run_p95_unified_eval.py
work="$base/new-calibration"
sbatch --wait experiments/p94/slurm_p95_build_verify.sh "$work"
sbatch --wait --array=0-2 experiments/p94/slurm_p95_o3_array.sh run-calib-case "$work"
python3 -B "$driver" finalize-calib --work-dir "$work" --ace-opt "$ACE_OPT" \
  --gem5 "$P95_GEM5" --workers 3
python3 -B "$p/verify_pipeline.py" --work-dir "$work" --ace-opt "$ACE_OPT" \
  --out "$base/new-pipeline"
```

## 四　联合窗口和 M64 交叉对照

运行一次 4 个窗口与 3 种策略的组合。`check-frozen` 和 `collect-eval` 都会从实际计数复算，`parsed.json` 只提供仿真墙钟耗时等元数据。若作业缺项，保留原始目录并查明原因。程序拒绝直接覆盖已启动的运行。

```bash
sbatch --wait --array=0-11 experiments/p94/slurm_p95_o3_array.sh run-eval-case "$work"
python3 -B "$driver" check-frozen --work-dir "$work"
python3 -B "$driver" collect-eval --work-dir "$work"
```

B0 需要原始同硬件控制组。只在有该记录且机器配置与模拟器摘要匹配时生成三窗口软件对照。没有 B0 的第四个窗口不参与此对照。

```bash
python3 -B "$p/compare_same_hardware.py" --work-dir "$work" \
  --controls "$base/archive/controls" --out "$base/same_hardware.json"
```

M64 交叉对照复用整 K 的冻结 guest，重建半 K guest。两种非零 SDE 输出先通过校验，再分别切换 L2 策略。每个单元只启动一次，可分配到不同计算节点执行。以下顺序运行版需要为四次模拟预留时间。

```bash
python3 -B "$p/cache_crossover.py" prepare --folder "$base/cache" --work-dir "$work" \
  --ace-opt "$ACE_OPT" --sde "$ACE_SDE"
for i in 0 1 2 3
do
  python3 -B "$p/cache_crossover.py" run --folder "$base/cache" --index "$i" --gem5 "$P95_GEM5"
done
python3 -B "$p/cache_crossover.py" collect --folder "$base/cache" --work-dir "$work"
```
