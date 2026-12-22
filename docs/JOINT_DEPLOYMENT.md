# 跨请求 ACE 与 DDR5 DIMM-PIM 联合部署

编译器把 Prefill 的网格、权重布局、切片层数 K、最大 Decode 批量 B、调度线程和 Serial/Cross 阈值写入同一个模型包。ACE 对请求 A 的一个块执行 K 层时，PIM 可以推进已完成 Prefill 的其他请求。对同一请求，所有 Prompt 块完成后才能开始自回归 Decode。一个切片至多接纳一批 Decode，没有就绪请求时只运行 Prefill。

- [P5 实测、留出验证与实验边界](../experiments/placement/P5_VALIDATION.md)
- [P4 验收记录](../experiments/placement/P4_JOINT_VALIDATION.md)
- [切片、队列和事件格式](PREFILL_CADENCE.md)
- [推荐器](../python/ace_compiler/deployment.py) 和 [运行时窗口重建](../python/ace_compiler/dispatch.py)

## 先跑通一个小模型

在配置好 ACE 工具链的 Linux 实验机上，从项目根目录运行以下命令。输出目录必须是新目录。权重来自 `--config` 生成的合成数据。使用真实检查点时，推荐阶段传入该目录的 `config.json`，构建阶段将 `--config` 换成 `--model` 并指定检查点目录。

```bash
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
bash scripts/build_ace_compiler.sh
w=$(mktemp -d "$PWD/build/release.XXXXXXXX")
python3 -B -m ace_compiler recommend --config models/qwen-tiny-cross.json \
  --slots 3 --cores 3 --max-seq 128 --memory-gib 2 --verify --out "$w/tiny.json"
python3 -B -m ace_compiler build --config models/qwen-tiny-cross.json \
  --deployment "$w/tiny.json" --out "$w/bundle"
python3 -B -m ace_compiler run --bundle "$w/bundle" --use-deployment \
  --requests examples/framework/tiny.json --verify --out "$w/run"
python3 -B -m ace_compiler replay --bundle "$w/bundle" --use-deployment \
  --requests examples/framework/arrivals.json --out "$w/replay"
python3 -B -m ace_compiler graph --bundle "$w/bundle" \
  --result "$w/replay/result.json" --out "$w/graph.json"
```

`--deployment` 会重新搜索并检查整个决策是否可复现，校验规范化模型配置，开启 fast runtime 和尾块内核。模型包的 `plan.json` 保存输入、选中项和实际阈值，完整候选集留在推荐结果中。模型包清单中的摘要用于检测误改，不提供签名认证。编译后用 `--use-deployment` 读取执行参数，显式冲突会报错。省略它可做手工消融，但需要自行匹配网格、内存与拓扑。

`run` 和 `replay` 默认使用 SDE 验证功能，追加 `--engine gem5` 可进行 O3 ROI 仿真。部署模式会带上核数、L2 拓扑、详细 PIM 计时、量子除数 8 和可缓存 I/O。常驻服务用 `python3 -B -m ace_compiler serve --bundle "$w/bundle" --use-deployment --out "$w/live"` 启动，监听实验机回环地址。向打印地址的 `/requests` 提交 JSON 请求数组，向 `/drain` 发送 POST 后排空退出。

## 用 7B 实测时延筛选待验证方案

```bash
python3 -B -m ace_compiler recommend --config models/qwen2.5-7b.json \
  --memory-gib 32 --cores 5 --slots 16 --max-seq 4096 --generation 128 \
  --rows 64 --kv 129 --decode-batch 4 --latency-goal balanced \
  --shape-calibration experiments/placement/p4_7b_shape_calibration.json \
  --out "$w/qwen7b.json"
```

这里 KV=129 表示本轮追加后共 129 行，微基准的 `s_kv` 为追加前的 128 行。该命令检查 2,880 个可行候选，优先推荐单份共享、1×4、专用 Decode 线程、K=2、B=3。它是这个工作点的**待测方案**。SLO 和性能仍需独立回放。K、网格和 B 上限在部署时选定，运行时按实际 M、就绪批量和平均 KV 选择 Serial/Cross。当前没有逐请求改变 K 或迁移权重。

根据证据范围选择推荐输入。

| 入口 | 作用 | 证据范围 |
| --- | --- | --- |
| 无额外输入 | 用 P3/P4 参考点、权重字节和带宽近似排序 | `analytical`，未知网格、其他模型的结果需实测 |
| `--shape-calibration` | 导入 2 个 Prefill 尾块和 40 个独立 Decode 观测，按真实批量和上下文插值 | `analytical-with-standalone-costs`，限 28 层 Qwen2.5-7B 维度、私有 512 KiB L2、B≤4。两层乘 14，分组及复制布局借用双通道 Decode，1×4 以外不计配对收益 |
| `--shape-calibration` 加载 P5 的 53 行文件 | 另外导入 8P 尾块及 5 对 Serial/Cross，分网格估计配对收益 | `analytical-with-2l-calibration`，只为 Shared、专用 Decode、64 行提供新的重叠系数。B2 借用 B3，候选的 `pair_anchor.borrowed_batch` 会记录该情况 |
| `--profile` | 以相同模型、网格、布局、掩码、K、线程和 L2 拓扑的配对观测拟合阈值 | 精确匹配 M/B/KV 后以观测中位数校准整个块的时间，标为 `matched-profile`。再加 `--measured-only` 可排除其他候选 |

`--measured-only` 只约束候选是否有配对观测。各切片的时间分配、排队和 token 间隔仍为模型估计。以下命令仅使用两层驱动的 3 对等工作量测量。两层画像不能用于 28 层模型。

```bash
python3 -B experiments/placement/p4_deployment_profile.py --out "$w/pairs"
python3 -B -m ace_compiler recommend --config "$w/pairs/config.json" \
  --profile "$w/pairs/profile.json" --measured-only --cores 5 --slots 5 \
  --rows 64 --kv 129 --decode-batch 4 --out "$w/paired.json"
```

每个 M 桶（≤16、≤32、≤64）和 B 桶（1、2、≥3）各拟合一个单调阈值。候选阈值取 0 和观测 KV 加一，最小化训练点上 Serial 与 Cross 所选时间之和，平局选较小值。未观测的桶沿用编译器默认表。balanced、私有 L2、专用线程的默认阈值为零，所有合法配对都选 Cross。评估自适应收益时须保留同 K、同布局的固定 Cross 对照。

## 保留并行窗口与固定 K/B

在 `recommend` 上增加 `--preserve-pairing` 可以保护专用 Decode 线程的分层交错窗口。编译器在每个 K 下检查同一组宽的无副本布局。如果选择性复制导致原来的并发范围缩短或消失，就屏蔽会改变层读取通道的候选并重新解背包。无副本方案仍然参与排序。该选项不会强制复制，也不承诺更短的时延。[独立确认实验](../experiments/placement/P5_REPLICA.md)包含一组回退的输入。

`fit-cadence` 为已有完整请求组对照的 TP4 合成模型选择固定 Cross 参数。它核对模型、工作量、请求组、门槛和计数，先要求所有训练请求均达标，再按总时长选最短的 K/B。与 `recommend` 的单块画像分开使用。该路径限定 4P+1D、2 GiB、私有 L2 和 Shared，构建时复核训练权重与 guest ELF。换工具链或模拟器后需要新证据。部署只接收不超过本次 KV 预留的请求。见 [P5 复现命令](../experiments/placement/P5_VALIDATION.md)。

## 搜索范围和约束

1. Prefill 取 1、2、4 或 8 个工作线程，TP 为 1、2 或 4。要求完整 GQA 组和合法面板宽度。网格写作行组数 × TP。专用线程占一个额外核，单槽无需专用线程。候选 B 受就绪槽位、命令上限 64 和用户上限约束，包含 1–4、较大二次幂、上限和画像中给出的合法 B。K 包含 0、1、2、4、四分之一深度、半深度和画像中出现的合法层数。K=0 表示整块完成后再调度。
2. 权重方案包含共享、G=4 或半深度的分层交错、选择性复制和完整复制。默认额外预算为投影字节的 6.25%、12.5%、25%。可重复传入 `--replica-budget-bytes`。预算是上限，实际增加量看 `replica_bytes`。每层 7 位掩码顺序为 Q、K、V、O、Gate、Up、Down。可用 `--benefits` 给出每个矩阵每块净节省的非负整数纳秒，格式为 7 元数组或逐层二维数组。无画像时按可避免的 PIM 窗口读取字节做 0/1 背包，不能由此推断节省的时延。
3. `--strict-channel-isolation` 仅搜索分层交错和完整复制。没有满足容量的方案时返回失败。隔离范围为重叠窗口的投影权重与 PIM 层访问，其他主机流量仍可能竞争。专用线程依据每层实际权重掩码分段。部分复制导致同时读取两池时，该层单独执行。运行时输出窗口计数和校验值，Python 根据队列和物理映射独立重建并核对。执行图中的 `dispatch_verified` 表示派发一致，实际时间重叠需查 ROI。
4. 使用 `prepare_batch` 计算同一组分配约束，包括嵌入与词表头、KV、前缀、环形队列、分片工作区和跟踪开销。每槽预留的 KV 行数为 Prompt 长度加生成上限减一，按偶数对齐。默认 128 个生成 token，`--verify` 另计 logits 和 KV 捕获。实际请求与捕获开关可能改变开销，运行前再次校验。24 GiB 只支持容量分析，不能构建此内存规格的 gem5 部署。
5. 对通过容量约束的候选，先最小化 TTFT 与 TPOT 的相对超限量之和，再最小化 `chunk_ms^w × token_interval_ms^(1−w) × (1 + 副本字节 / 投影字节)`。balanced、ttft、tpot 的 w 分别为 0.5、0.8、0.2。多槽时，块时间是各切片估计耗时之和，间隔取最长切片耗时乘以向上取整的 (槽数−1)/B。单槽只按块时间和内存倍率排序。这里的 TTFT 目标仅对应单个块，未包括整段长 Prompt 和到达排队时间。非零 `violation` 表示所有候选都未达到给定代理目标。

[28 层服务投影](../experiments/placement/P4_PROJECTION.md) 另行使用固定到达序列与队列模拟，便于观察重负载时的尾延迟。它与推荐器的单工作点排序用途不同。
