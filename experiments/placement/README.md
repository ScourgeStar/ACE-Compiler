# BF16 单份权重、跨请求错层与选择性复制

最新结果见 [P6.1 验收](P61_VALIDATION.md)。本页保留早期单核、单命令布局实验的配置和比较方法。多核网格、异步队列及动态切片采用独立的实验记录。

[测量结果](RESULTS.md) · [实验汇总](report.json) · [7B 容量边界](capacity.json) · [三层验证](odd.json) · [跨目录复测](repeat.json) · [成本和能耗口径](ECONOMICS.md)

## 比较对象

采用相同的四个 DDR5-4400 32 位子通道、每通道两个 rank、2 GHz 单核 O3、BF16 操作数及 FP32 累加。每条 PIM 命令为一条单向量 GEMV、QK 或 PV。全部主实验使用 2 GiB 模拟内存、三槽、每轮最多两条 Decode。硬件都装有四条具备 PIM 能力的通道，CPU 对照不提交 PIM 命令。内存计划中的 `pim_channels` 表示该策略允许使用的通道数。计价时，等硬件对照统一按安装四条通道计算。实际采购时可用独立情景比较 0、2 和 4 条通道的价格。

| 编译参数 | 常驻投影与 KV 放置 | 跨请求配对时的行为 |
|---|---|---|
| 不传 `--placement` | 保留历史 2+2 和按槽预留的 CPU 前缀 | 原有同层执行 |
| `cpu` | 单份缓存主存面板和 CPU KV | ACE Prefill，CPU 有序 FP32 归约 Decode，设备在途时间应为零 |
| `full` | 主机两通道 VNNI2 副本，另两通道行主序矩阵和 KV | 同层配对，作为全复制基线 |
| `shared` | 单份面板和 KV，四通道按 64 字节交织 | 同层配对 |
| `grouped` | 单份面板，偶数层及其 KV 在 0、1，奇数层及其 KV 在 2、3 | 同层，隔离物理分组的影响 |
| `staggered` | 同 grouped | 先 D0，再 P0 + D1、P1 + D2，最后 P末层单独执行 |
| `selective` | 同 staggered，增加编译器选定的缓存主存副本 | 同 staggered，ACE 从副本或共享面板读取 |

每种新布局均允许用 `--policy serial` 关闭交错。单层自动采用同层顺序。每个请求只在全部 Prompt 完成且 KV 发布之后进入 Decode。一次只有一个逻辑 PIM 命令在途，多路 Decode 使用已有轮转机制。CPU 基线使用同一 ACE Prefill 内核和软件面板归约，尚未调优到工业库性能上限。

## 实现与约束

1. [规划器](../../python/ace_compiler/placement.py)给每层的 Q、K、V、O、Gate、Up、Down 分配 7 个位。每个候选项的成本是常驻 BF16 字节数。稀疏动态规划求解可加非负收益下的精确 0/1 背包，平分时依次选择更低容量、更小位图。超过规模限制会报错。默认收益为每个 Prefill 块可避免的窗口逻辑读取字节数，无法代表缓存命中率或真实时延。
2. [编译管道](../../python/ace_compiler/pipeline.py)将模式及各层复制位图写进 MLIR。[分区 Pass](../../lib/Transforms/ACEHeteroPasses.cpp)检查层数和掩码，生成各层通道、错层标志与面板命令。优化后 IR 的属性和 LLVM 调度回调必须一致。生成的 `placement.h` 直接参与 AOT 编译。`plan.json` 留存预算、选择、目标和收益向量。CPU 基线沿用逻辑面板命令，在 C 后端同步执行。
3. [运行时](../../runtime/ace_inference.c)按队列最多一个活跃 Prefill 的约束，为每层只保留一个 CPU 前缀。发布、取消及槽位回收遵循请求所有权。前缀仍按最大 KV 长度预留。若未来允许多个未完成的 Prefill，必须同步改变这条约束。PIM 保持每槽独立 KV。
4. 新的 PIM GEMV 操作码 4 与 ACE 共用 VNNI2。逻辑矩阵元素 (i,j) 在长度为 K 的面板中索引为 `(j/32)*K*32 + (i/2)*64 + 2*(j%32) + i%2`，除法取整。分配后只初始化一次。CPU 通过可缓存虚拟别名读取不可变投影，PIM 和初始化使用相同物理页的无缓存映射。KV 和命令向量始终走无缓存映射。只读由运行时约束，模拟器没有加入新的硬件一致性协议。主机参考后端继续使用行主序，独立于面板索引。
5. [补丁 0015](../../third_party/gem5-patches/0015-mem-allow-shared-panel-weights-and-reserve-SE-window.patch)在 SE 分页前保留操作数区间。共享模式将窗口放在 DRAM 末端。分组模式以物理内存中点为奇数层起点，偶数层和命令向量向低地址延伸，页对齐后才分割。普通主机分配使用第一个连续空闲区间，奇数层之后的尾部余量暂时不能借给主机。因此取消全复制后仍存在分区导致的容量损失。
6. [图展开](../../python/ace_compiler/graph.py)在每个 epoch 的 `layer_order` 中列出由编译计划和实际请求批次推导的层号、复制位图、PIM 掩码。运行时顺序另用[链接探针](../../tests/framework/test_layer_skew.py)检查。逻辑配对和命令在途时间都不能当作真实的硬件忙碌交集。

## 复现流程

实验机使用 `~/workspace/ACE-Compiler-placement` 与独立的 `~/workspace/gem5-placement`。已有的 `~/workspace/gem5` 不需要修改。新环境可按[补丁说明](../../third_party/gem5-patches/README.md)依次应用 0001–0015，然后用 `scons -j8 build/X86/gem5.fast` 构建模拟器。脚本默认使用同级的 gem5-placement，也可通过 `ACE_PLACEMENT_GEM5` 指定二进制。

```bash
cd ~/workspace/ACE-Compiler-placement
mkdir -p build
job="$(mktemp -d "$PWD/build/replicas.XXXXXXXX")"
taskset -c 16-31 bash scripts/check_placement.sh "$job/run"
bash scripts/check_placement.sh --audit "$job/run"
python3 -B experiments/placement/capacity.py --format markdown
```

[统一脚本](../../scripts/check_placement.sh)运行编译器检查、数值及窗口测试、独立校准和不同容量预算的等工作量实验。审计模式重读报告、客体二进制输出、事件、配置和统计文件。单独验证奇数层、多块 Prompt 和跨层混合复制可运行以下命令。

```bash
source scripts/framework_env.sh
taskset -c 16-31 python3 -B experiments/placement/odd.py --out "$job/odd"
taskset -c 16-31 python3 -B experiments/placement/repeat.py \
    --source "$job/run" --out "$job/path-length-check"
```

计时使用固定的客体参数及相对权重路径。gem5 SE 会将 `/proc/self/exe` 解析成宿主机真实路径。为防止路径长短改变启动过程及计时区入口状态，回放在独立的等长临时目录下使用 SHA-256 一致的客体副本。数值检查不参与计时。[复测脚本](repeat.py)改用不同长度的输出目录，校验两组校准和三组推理的完整回放记录、计时和物理流量。另检查两种等价的零复制计划是否生成同一二进制及相同的测量结果。

仅校验仓库中保存的摘要时，可直接使用 Python 3.11 或更新版本运行 `python3 -B experiments/placement/test_results.py -v`。这会重新求解容量、预算和复制位图，核对工作量、时延及三层错层顺序。重新审计原始二进制证据需要保留实验目录，在实验机上运行前述 `--audit` 命令。

生产入口沿用原有 CLI。在不加载检查点的情况下，可以先按请求和物理内存上限推导可用副本空间。下面的 7B 示例只估算容量。

```bash
bash scripts/ace.sh memory-plan --config models/qwen2.5-7b.json \
  --requests examples/framework/batch.json --slots 3 --decode-batch 2 \
  --memory-gib 32 --placement selective
```

`memory-plan` 省略副本预算时，从主机可用空间扣除前缀、激活、临时权重和余量，再执行选择。构建模型时传入同一 `replica_budget_bytes` 及收益文件。固定预算的可运行小模型示例为

```bash
bash scripts/ace.sh build --config models/qwen-tiny-cross.json \
  --placement selective --replica-budget-bytes 147456 \
  --benefits "$job/run/training/benefits.json" --out "$job/model"
bash scripts/ace.sh run --bundle "$job/model" --requests examples/framework/batch.json \
  --engine gem5 --simulator ../gem5-placement/build/X86/gem5.fast --verify --pim-detail \
  --slots 3 --decode-batch 2 --memory-gib 2 --out "$job/checked"
```

[收益校准](train.py)使用单独的三请求负载，在零复制基线上逐次只复制一个矩阵。取 `max(0, T_zero - T_i)` 作为收益，单位为模拟 tick。固定该计划后才在四请求负载上测量。计时变化包括地址、缓存和执行顺序的影响，不能拆成可任意叠加的物理时延。收益只属于相应模型与负载，禁止将 Tiny 的数值当作 7B 实测数据。

## 合并与数据

本分支基于 `cb15f54`。若同时合入将模拟入口移动至 `sim/se_ace_pim.py` 的目录调整，保留移动后的入口并合入本分支的窗口参数、页保留及别名映射。新增的共享窗口测试从 `framework.SE` 取得路径，无须保留两份驱动。原始 gem5 输出仅存实验机，仓库只保留复现脚本与摘要。
