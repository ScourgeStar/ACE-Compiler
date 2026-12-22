# P5 选择性复制的组合验证

**在本次 H64 实验中，编译器应保留单份权重并分层交错。** 36 KiB 可用预算只限定副本上限。原 40 组实验中的单矩阵收益法在训练与留出请求上都更慢。按字节数选出的组合在训练上领先 0.73%，在留出上落后 0.10%。后续先做了 2 组保留并发窗口的探索，再用 5 对新请求做了 20 组独立验证。保留窗口避免了原收益法的明显退化，与单份权重相比仍未取得稳定收益。

## 固定条件与证据

[训练归档](p5_replica_profile.json) 记录四层合成模型的 32 组测量、模型与工具指纹、编译器输入和逐层候选掩码。[组合归档](p5_replica_validation.json) 另存两次事先指定的组合探测和三种方案在两组请求上的六次运行。共 40 组 gem5 X86 O3 ROI，使用同一版本的编译器和模拟器。权重分配、初始化和打印耗时不计入 ROI。

- 模型为 BF16 输入与权重、FP32 累加，H=64，FFN=128，4 个 Q 头与 2 个 KV 头，每头 16 维。七个投影共 288 KiB，副本预算为投影总量的 12.5%。投影本身小于每核 512 KiB 的私有 L2。不能将结果用作 7B 的收益输入。
- 两个 2 GHz 核分别运行 ACE Prefill 和 DIMM-PIM Decode 派发。四个 DDR5-4400 32 位通道分为两池，每通道 2 个 rank，每 rank 含 8 组共 32 个 bank。PIM 按 rank 建模，启动延迟 150 ns，内部带宽系数 4，量子除数 8，16 路归约。启用可缓存 I/O，KV 栅栏 20 ns，每条缓存线写回代价 4 ns。
- 使用 Cross 调度，两个槽位，Decode 批宽 B=1，分层组宽 G=2，交错距离为 2，每轮 Prefill 处理 K=2 层。训练请求的 Prompt 长度为 6、16，留出请求为 14、9，输入 token 也不同。两组都分别生成 3、1 个 token。一个请求从 Prefill 进入 Decode 后，另一个请求进行 Prefill。
- 各组内核对请求、输出、层范围、Decode 批次和计算量。每次均有 2 个 Prefill 块、2 步 Decode、9,216 个 MatrixOp、88 条 PIM 命令、144 个 rank 作业。训练和留出的 PIM MAC 数分别为 302,592 和 310,784。每次最大不可抢占量子均为 339.460 ns，四通道刷新超期均为零。两组 KV 可见时间分别为 1.088 和 1.120 µs，一致性计数对应 2.624 和 2.720 µs。
- 每次 SDE Serial、SDE Cross 与 gem5 Cross 输出逐字节相同，对照 NumPy 参考时最大绝对 logits 误差为 2.98×10⁻⁸，KV 误差为零，贪心序列一致。原始回执、派发校验值和 DDR 计数由 `recheck` 复核。仓库保留摘要供离线重算。

## 从单矩阵到完整掩码

掩码从低位到高位依次为 Q、K、V、O、Gate、Up、Down。每层分别测无副本和七个单矩阵副本。用同层对照的 ROI 减去干预 ROI，除以两个 Prefill 块，按 ns 四舍五入，正值表示节省时间。保留有符号结果，将负值截为 0 后交给编译器的 0/1 背包求解器。字节法对照使用相同预算和同一求解器，以矩阵字节数为分值。两者只负责提出候选。

| 探测，层索引从 0 开始 | 单矩阵收益和，ns/块 | 实测节省，ns/块 |
| --- | ---: | ---: |
| 第 1 层 K + V | −140 | +1,534 |
| 第 1 层 O + Gate | +2,988 | +285.25 |
| 训练，收益法组合 | +9,734 | −9,789.75 |
| 训练，字节法组合 | +5,657 | +1,427.25 |

单层探测使用该层扫描的无副本对照 389.2090 µs。整组复测使用同一轮重新运行的无副本对照 389.7915 µs。两次运行的请求、二进制与输出相同，ROI 差 0.5825 µs，已经大于字节法在留出组上落后的 0.3980 µs。各轮的基线分开使用。

| 方案 | 逐层掩码 | 副本 | 训练 ROI，µs | 留出 ROI，µs | 配对步数 | 留出在途重叠，µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 单份权重分层交错 | [0,0,0,0] | 0 | 389.7915 | 391.1515 | 2 | 7.730307 |
| 收益法 | [7,0,1,10] | 36 KiB | 409.3710 | 413.3580 | 1 | 3.749324 |
| 字节法 | [27,0,0,0] | 36 KiB | 386.9370 | 391.5495 | 2 | 7.475095 |

收益法降低了留出请求的主机读取量，从 548,992 B 降至 515,712 B，但总 ROI 增加 5.68%。[派发逻辑](../../python/ace_compiler/dispatch.py) 可以解释其中一项变化。高地址池的第 2、3 层各有部分矩阵复制到低地址池，剩余矩阵仍驻留高地址池。第二个 Prefill 切片的两层都访问两池，找不到互不争用的 Decode 池，实际配对步数从 2 降至 1，配对轮次的派发窗口从 4 降至 2。仅统计在途重叠的变化无法分解全部时延差异。

## 选择与复现

[导出脚本](p5_replica_export.py) 按三种完整方案的训练 ROI 从小到大选一个候选，同值优先节省副本。留出请求只检查该候选是否严格快于单份基线，未通过就回退到基线，不再按留出结果挑选其他组合。本例的训练赢家是字节法，最终导出 `placement=staggered`、零副本。该规则用于复核已有结果，尚需更多独立负载做前瞻验证。它只在本实验中生效，不改全局部署默认值。

在配置好的实验机项目根目录离线重算并运行回归测试。只使用摘要时无需启动 gem5。

```bash
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1
p=experiments/placement
work=$(mktemp -d "$PWD/build/replica.XXXXXXXX")
python3 -B "$p/p5_replica_export.py" --out "$work/export"
python3 -B tests/framework/test_p5_replica.py -v
```

`decision.json` 保存选中方案的 `build_options` 和证据摘要，`scope.json` 保存适用范围，`config.json` 保存模型配置。单矩阵分数另存为 `candidate_benefits.json`，只用于复现候选。它不能替代针对整组掩码的计时。

从头运行时使用新目录并保持工具链和源码不变。以下命令先测干预组，冻结预算选择后再跑完整组合和留出组。若已有原始数据，设置对应的 `root` 和 `work` 后只运行最后的 `recheck`。

```bash
for layer in 0 1 2 3
do
  python3 -B "$p/p5_replica_measure.py" --out "$work/raw" --layer "$layer"
done
python3 -B "$p/p5_replica_measure.py" --out "$work/raw" --layer 1 --masks 6 24
roots=("$work"/raw/experiment-*)
test "${#roots[@]}" -eq 1 || exit 1
root="${roots[0]}"
python3 -B "$p/p5_replica_profile.py" fit "$root" --out "$work/frozen" --budget-bytes 36864
python3 -B "$p/p5_replica_profile.py" validate "$root" --out "$work/frozen" --controls
python3 -B "$p/p5_replica_export.py" --profile "$work/frozen/profile.json" \
  --validation "$work/frozen/validation.json" --out "$work/reproduced"
python3 -B "$p/p5_replica_profile.py" recheck "$root" --out "$work/frozen" --controls
```

新工具链、构建路径和源码版本可能改变回执或 ROI。对超出缓存容量的模型做下一轮测量时，应同时记录候选造成的派发窗口变化，并用多组独立请求重复验证，再判断副本收益是否覆盖其内存成本。

## 保留原有并发窗口

使用 `recommend --preserve-pairing` 可以要求专用 Decode 线程的选择性复制候选保留同组宽、同切片宽度下单份权重的并发范围。[实现](../../python/ace_compiler/replica_windows.py) 逐切片调用 `pool_windows`，要求基线每个并发窗口的 Prefill 和 Decode 层区间都被候选的同一个窗口覆盖。只看是否存在配对会漏掉区间缩短，例如掩码 [0,0,1,0] 在 K=2 时仍有两步配对，但第二段可配对的 Prefill 范围从 [2,4) 缩为 [3,4)。

通过检查就保留原掩码。若有窗口丢失，先将复制后会改变读取通道集合的层的分值清零，再调用原背包求解器。该保守策略能恢复原有配对范围，但可能排除一部分可行组合。它不保证最优，也不消除队列、缓存或主机流量的影响。没有启用该选项时保持原部署搜索，非专用线程的候选也保持原样。

原收益法在整块 K=0 时原本只有一个并发窗口，仍可保留 [7,0,1,10]。在 K=2 时，新候选为 [15,1,0,0]，使用 32 KiB，分值为 7,282 ns/块。两段均能配对，派发窗口恢复至 4 个。用原训练和留出请求做的[两次补测](p5_replica_windows.json)分别为 386.7905 和 389.8495 µs。此前已查看过这两组请求的结果，故将其列为事后探索，不纳入原 40 组验收。

## 五组新请求的独立验证

在任何新运行开始前，[实验脚本](p5_replica_confirm.py) 固定上述四套 ELF、输入种子和长度、调度参数以及对比口径。设计指纹为 `791e3295adaec236b7d3812b802da8c53b73557ddfc8fed916429b79a475532f`。各方案使用同一组输入，程序与结果目录等长。输入 token 由每个种子独立生成，每对请求仍生成 3、1 个 token。预设主要指标为零副本 ROI 减去保留窗口方案 ROI，同组相减，正值表示节省时间。所有请求均未参与候选拟合，结果也不用于重新挑选掩码。

[20 组原始测量的摘要](p5_replica_confirm.json) 记录了所有种子和候选。下表以 µs 为单位。

| 种子 | Prompt 长度 | 零副本 | 单矩阵收益法 | 字节法 | 保留窗口 | 保留窗口节省 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1103 | 6、16 | 389.6505 | 408.9220 | 387.5280 | 386.9790 | +2.6715 |
| 2207 | 14、9 | 392.6580 | 414.5790 | 393.3695 | 391.9630 | +0.6950 |
| 3301 | 8、12 | 375.9730 | 397.5890 | 375.8460 | 375.5550 | +0.4180 |
| 4409 | 10、14 | 393.4980 | 415.0585 | 393.3380 | 392.5320 | +0.9660 |
| 5519 | 12、10 | 384.8750 | 407.9910 | 386.9375 | 386.3580 | −1.4830 |

| 相对零副本 | 胜 / 负 | 中位节省，µs | 节省范围，µs |
| --- | ---: | ---: | ---: |
| 单矩阵收益法 | 0 / 5 | −21.6160 | −23.1160 至 −19.2715 |
| 字节法 | 3 / 2 | +0.1270 | −2.0625 至 +2.1225 |
| 保留窗口 | 4 / 1 | +0.6950 | −1.4830 至 +2.6715 |

保留窗口方案的相对节省中位数为 0.177%，各组从 −0.385% 到 +0.686%。它在五组中都快于丢失配对的单矩阵收益法。与零副本的差异很小，仍有一组退化。该实验支持在候选生成时检查并发范围，尚不能证明部署时应默认复制。原 40 组的零副本决定保持不变。

[原始审计](p5_replica_confirm_audit.py) 核对四套程序、请求和原始回执。每组输出在四个候选间相同，SDE Serial、SDE Cross 与 gem5 Cross 输出逐字节相同，独立 NumPy 对照最大绝对 logits 误差为 2.98×10⁻⁸，KV 误差为零。每次有 9,216 个 MatrixOp、88 条命令、144 个 rank 作业，按输入长度复算 PIM MAC，最大不可抢占量子为 351.260 ns，刷新超期均为零。两次补测和 20 次独立验证均记录独立源码指纹，归档中的 `dirty=true` 反映实验期间存在开发中的源码。确认阶段直接复用已经冻结的可执行文件。

## 复核保留窗口与独立验证

下列命令可在前文导出的目录上验证部署搜索和两个增量归档。推荐器仍在全部合法方案中搜索，开启检查不强制最终选择副本。

```bash
python3 -B -m ace_compiler recommend --config "$work/export/config.json" \
  --benefits "$work/export/candidate_benefits.json" --replica-budget-bytes 36864 \
  --preserve-pairing --cores 2 --slots 2 --decode-batch 1 --rows 16 --kv 8 \
  --memory-gib 2 --max-seq 16 --generation 3 --verify --out "$work/plan.json"
python3 -B "$p/p5_replica_windows.py"
python3 -B "$p/p5_replica_confirm_audit.py"
python3 -B tests/framework/test_replica_windows.py -v
```

若有前文得到的 `$work/frozen`，可执行下列命令生成新增的两次补测和独立输入组。冻结阶段要求四套 guest ELF 与归档的哈希一致。更换构建环境导致哈希变化时应另建实验基线。已有原始数据时，只需执行带 `--recheck` 的补测复核命令和最后一行独立审计。

```bash
python3 -B "$p/p5_replica_windows.py" --work "$work/windows" --out "$work/windows.json"
python3 -B "$p/p5_replica_windows.py" --work "$work/windows" --out "$work/windows.json" --recheck
python3 -B "$p/p5_replica_confirm.py" freeze --work "$work/confirm" --bundles "$work"
python3 -B "$p/p5_replica_confirm.py" measure --work "$work/confirm" --jobs 4
python3 -B "$p/p5_replica_confirm_audit.py" --work "$work/confirm" --out "$work/confirm.json"
```
