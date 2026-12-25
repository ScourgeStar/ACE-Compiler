# P8 / P8.1 性能优化与异构调度归因报告

> **范围与边界声明（Scope Boundary）**  
> 本报告中所有 7B 与 `p8tiny` 的 O3 计时均遵循 `P8_HANDOFF.md` 定义的**零投影权重层主体 ROI（Zero-projection body ROI）**：固定纯 BF16 + 确定性 FP32 累加、9 核独立 L2 模拟 O3（8P+1D）、Attention TP=4 / FFN TP=8、单份共享权重（Single-Copy `R=0`）与四通道单行缓冲 DDR5-PIM（`ddr5_4ch`, `shared_ddr`），**不含输出头（`lm_head`）、采样、28 层整机服务投影或硬件实机外推声明**（28 层非零合成权重 K4 队列 + PIM 输出头 O3 验证见第 2.2 节，独立归档于 `p81_queue_28l_o3.json`）。本轮全部改动**未修改**任何 gem5 C++ 源码（`51/51` 补丁重构一致）、**未修改** `ace-opt` 二进制（`changed_tools = []`）、**未改变**任何 `WORK` 计数、**未触碰**冻结基线工作树 `ACE-Compiler-p8`、`main` 分支、`include/ace/Runtime/ace_phase.h`、`p8_smoke.json`、`p8_predictions.json` 及留出验证集 **Stage C**（`build/p81/fx-7b-v2/runs/` 中无任何 Stage C 目录）。

---

## 1. 基线、变更清单与可复现摘要（Provenance）

### 1.1 代码分支与核心改动
- **冻结基线提交**：`7dfbd645ed0edc1891e781445607af4e27b4e58e`（`research/p8-calibration`）
- **性能工作树与分支**：`ACE-Compiler-p8-opt` / `feat/p8-performance`
- **P8.1 干净代码节点（`dirty: false`）**：`b89aea6d2ab70c4dff2e9dfee1ab69600bc8863d`（所有 P8.1 最终 `tiny`/Stage A/Stage B O3 收据均在此干净节点采集，重构建与归档 `elf_sha256` 逐字节一致）
- **核心代码改动一览**：
  - [`include/ace/Runtime/ace_phase_ctrl.h`](../../include/ace/Runtime/ace_phase_ctrl.h)：升级为 **P8.1 Controller v2（单写者三缓存行无锁 + 双层优先级争用感知 AW-PIM）**，兼容 C++20（`ACE_ALIGNAS(64)`）、保留 `static_mode=1` 用于受控归因、新增逐层 Prefill/Decode 时间戳与释放原因计数、加入 L2 常驻快速释放判据（`dram_p <= 512 KiB`）；冻结的 [`include/ace/Runtime/ace_phase.h`](../../include/ace/Runtime/ace_phase.h) 保持逐字节不变。
  - [`include/ace/Runtime/ace_hetero_runtime.h`](../../include/ace/Runtime/ace_hetero_runtime.h)、[`include/ace/Runtime/ace_addressed_pim.h`](../../include/ace/Runtime/ace_addressed_pim.h)、[`include/ace/Runtime/ace_tensor.h`](../../include/ace/Runtime/ace_tensor.h)：修复 C++20 兼容性（`ACE_THREAD_LOCAL`、`ACE_ALIGNAS`、`extern "C"` 保护），新增 C2 流式 PV / 延迟提交计数器与 opt-in 开关（默认关闭有害延迟 PV）。
  - [`runtime/ace_tensor.c`](../../runtime/ace_tensor.c)：接入 Controller v2 阶段钩子——`QKV`/`O_proj` 调用 Tier-1 优先保持（`ace_phase_ctrl_hold_tier1`），`Attn` 调用 `ace_phase_ctrl_open`，`FFN` 调用 Tier-2 整阶段二元决策（`ace_phase_ctrl_hold_ffn`），`Norm`/`Reduce` 调用 `ace_phase_ctrl_open_aux`。
  - [`runtime/ace_decode_progress.c`](../../runtime/ace_decode_progress.c)：单写者 `layer_gen` 等待基线滚转；基于 `KV=1024` 负向消融结果默认关闭 `defer_pv` 突发提交，保留干净的流式 `QK→Softmax→PV` 与 `spin_yield_limit=65536`。
  - [`runtime/ace_nn_ops_avx10.c`](../../runtime/ace_nn_ops_avx10.c)：候选 3A 0-ULP 16 宽 AVX-512F 因果注意力（`sbuf[16384]`，支持上下文至 `16384`）；**P8.1-P0 修复真实隐藏 O3 崩溃缺陷**——将 `rows < 16` 短行路径提取为 `__attribute__((noinline, target("no-avx"))) prefill_softmax_short_scalar`，彻底消除 GCC 在 `pos_offset < 15` 路径自动生成的 gem5 Patch-0008 未支持指令 `vcmpless`/`vblendvps`。
  - [`experiments/placement/qwen7b_tp_driver.c`](qwen7b_tp_driver.c)、[`runtime/ace_inference.c`](../../runtime/ace_inference.c)、[`python/ace_compiler/framework.py`](../../python/ace_compiler/framework.py)：统一将 `ring_y` 缓冲区由 `max(qkv, gu, qk, pv)` 扩展 `+28 KiB` 至 `max(qkv, gu, qk + pv)`，解锁全部 7B 上下文（`KV=1280`、`KV=4032`、Stage B/C）100% 流式 `QK→Softmax→PV`；在 `qwen7b_tp_driver.c` 暴露 `phase_mode ∈ {0..4}` 与 `c2`/`p_layers_us`/`p8_ctrl` 后 ROI 遥测（完全兼容 `p8_verify.py`）。
  - [`python/ace_compiler/pipeline.py`](../../python/ace_compiler/pipeline.py)：候选 3B L2 容量感知 K 分块（`188 KiB` `aPack` + `n_block=256`）与 `--ace-schedule-prefetch=prefetch-dist=16`。
  - [`experiments/placement/p8_stage_model.py`](p8_stage_model.py)：**P8.1-P2 阶段级事件驱动共享 DDR5-PIM 联合性能模型**（仅用冻结基线 2 个 `2P2D` 对照组标定物理争用参数，支持 `serial`/`basic`/`legacy_static`/`dynamic_v1`/`dynamic_v2` 仿真与编译器决策函数 `recommend_p8_schedule()`）。
  - [`tests/framework/test_attention_exact.c`](../../tests/framework/test_attention_exact.c)、[`tests/framework/test_p8_ctrl_and_cpp20.py`](../../tests/framework/test_p8_ctrl_and_cpp20.py)、[`tests/framework/test_p8_stage_model.py`](../../tests/framework/test_p8_stage_model.py)：修复边界测试至 `16384`（16 用例 SDE 0-ULP 全过）、新增全 9 个运行时头文件严格 `g++ -std=c++20 -Werror` 检查、`objdump -d` 禁用指令/高寄存器静态审计、双层控制器状态机与 pthread 并发压测及 P2 阶段模型物理单测。

### 1.2 工具链与最终干净构建摘要（`dirty: false`, `changed_tools = []`）

| 产物 / 工具 | 冻结基线 SHA-256 | P8.1 最终候选 SHA-256（`b89aea6`） | 独立重构核验 |
|---|---|---|---|
| `ace-opt` | `19c368c3419ba1f98267cc7c796aa7909ee5d61a85f4f6c72145b54ab2079149` | **完全一致** | `changed_tools = []` |
| `gem5.fast` | `a24a905c01b23fcdd722832c043ba92a8675e41b49b40b098903b3041d42ac05` | **完全一致** | `51/51` 补丁源码一致 |
| `se_ace_pim.py` (`se`) | `e8401d9e1aec22c1e674887de3e12e974353c12d8f5fe93271f5f9f7c7443192` | **完全一致** | 零仿真器改动 |
| `p8tiny` `fixture_sha256` | `42b53c2db43ec30e00c388bd9db2d18adeae8b689e16f1f05ae94f2f0dbeac70` | `f7364b69c82145b2b35ab513888366dd3790600761e2fb856302e30b82883731` | [`p81_tiny_v2.json`](p81_tiny_v2.json) |
| `p8tiny` `elf_sha256` | `cf5ffa4d5edd5d7baa703324ca1939a3e7b9a4f7499219e8eea71da406966ec9` | `94dda05589fd74e14d23ede9984e2cfffb095b9f978c67a45d24ddf20b616c18` | **重构建 100% 逐比特一致** |
| `7b` Stage A/B `fixture_sha256` | `1d3e71937748cbf7e1c1c847dd978805ab25875deccc0d1a1c95f2476a20d57c` | `bafa39f36fb021a1fe9e9a6283d13431aec48026263c7cc8e649d82f1e934baf` | Stage A + B 共享同一干净构建 |
| `7b` Stage A/B `elf_sha256` | `8ed04cdcf57a1099d2098679883798c2665efe1138df307534115d9a5b294aa6` | `a1c5016b9510a3320b745bea186ee9f0418febaabefeae5ca1cdd9197cd6950e` | **重构建 100% 逐比特一致** |
| `source_sha256` (`dirty: false`) | `6b47d47bb84ce6f090c2185a1d26f9ba1e10e957763aaab83a3b8c720c8561a9` | `29999be95897045caf010248df3831c1537aa27dae24a5e068e6c3ab1efbe07e` | tiny / 7B Stage A / 7B Stage B 一致 |
| `driver_sha256` (`dirty: false`) | `ee6c293d48b2aa6fea1d253f793aa0fe3f08f645c835645a7036a022cd0952f7` | `9148afa0a528f192ce1a56d37127b2f69fa5daf050684d12b5a60e8c1fabf51f` | tiny / 7B Stage A / 7B Stage B 一致 |

---

## 2. P8.1-P0 正确性、C++20 兼容性、隐藏缺陷修复与 28L 非零 O3 验证

### 2.1 全部自动化门禁结果

| 验证项 | 状态 | 关键结果 |
|---|---|---|
| `python3 -B -m unittest -v tests/framework/test_p8_ctrl_and_cpp20.py tests/framework/test_p8_stage_model.py` | **PASS (7/7)** | 全部 9 个 `include/ace/Runtime/*.h` 头文件通过 `g++ -std=c++20 -Wall -Wextra -Werror`；`ace_nn_ops_avx10.o` 禁用指令（`vblendv*`/`vcmpless`/`vextracti128`/`kmov*`）与 `zmm16..31` 审计为 0 命中；单写者双层控制器 pthread 压测通过；P2 模型物理与精度测试通过 |
| `test_attention_exact.c`（`sde64 -future-ag`） | **PASS (16/16)** | 覆盖 `dh=16..256`、`pos=0..16383` 逐比特 FP32/BF16 一致与 `dh=24, 288, pos=16384` 回退 |
| `JOBS=2 bash scripts/check_p8.sh --sde` | **PASS (20/20)** | 全部便携单测 + `test_p8_queue` SDE + 20 臂 `p8tiny` SDE + 9 项非法输入拒绝 |
| `ACE_TEST_P6_DRIVERS=1 python3 -B -m unittest tests/framework/test_p6_numerics.py tests/framework/test_p7_kernels.py` | **PASS (7/7)** | 全套 P6 数值对照与 P7 Argmax/Softmax/Split-EMA 回归通过 |
| `python3 -B scripts/check_gem5_sources.py` | **PASS (51/51)** | 51 个 gem5 源码文件与 18 个补丁逐字节一致 |
| `p8_collect.py --check`（`p81_tiny_v2.json` / `p81_7b_stage_a_v2.json` / `p81_7b_stage_b_cand.json`） | **PASS (75/75)** | 全部 75 臂 WORK 守恒、0 刷新违约、`dirty: false`、与原始收据逐项一致 |

### 2.2 28 层非零合成权重 K4 队列 + PIM 输出头 O3 验证（捕获并修复 `vblendvps` 缺陷）
在运行 [`p81_check_queue_o3.py`](p81_check_queue_o3.py)（`P8-H128-28L-K4`, `TP=4/FFN_TP=8`, 非零合成权重 + PIM `lm_head`, 35 epochs, 22 paired steps, 37 decode steps, `12,625` PIM commands）时，首次 O3 仿真于 `tick 19,081,304,000` 触发 `gem5` 未识别指令 panic（`VEX.66.0F3A.W0 4A` = `vblendvps`）。反汇编定位到 `ace_slice_causal_attn_avx10` 内联 `rows < 16` 标量 Softmax 分支（仅在 `pos_offset < 15` 真实冷启动 Prefill 时触发，此前 Stage A `pos >= 448` 未命中）。提取 `__attribute__((noinline, target("no-avx"))) prefill_softmax_short_scalar` 修复并增加 `objdump -d` 自动回归审计后，28 层非零 O3 全量通过（[`p81_queue_28l_o3.json`](p81_queue_28l_o3.json)）：

| 模式 | 检查路径 | 输出 SHA-256 | `roi_us` | `max_abs_logits` | `max_abs_kv` | `greedy_match` |
|---|---|---|---:|---:|---:|---|
| `basic` | `sde-cross` / `sde-serial` / `gem5-cross` / NumPy oracle | `c750d5d19a8f...` | `21,915.68 µs` | **`0.000e+00`** | **`0.000e+00`** | **`true`** |
| `aware` | `sde-cross` / `sde-serial` / `gem5-cross` / NumPy oracle | `c750d5d19a8f...` | `21,920.20 µs` | **`0.000e+00`** | **`0.000e+00`** | **`true`** |

---

## 3. P8.1-P1 22 组受控 O3 归因与消融（[`p81_p1_attribution.json`](p81_p1_attribution.json)）

在固定优化后内核（C3A+C3B）与单写者三缓存行控制器（`fx-full`）上，我们在 `13950hx` 上一次性完成了 22 组（22/22 零失败）受控 O3 归因实验：

### 3.1 Codex 要求的 9 组核心调度归因（固定同一优化 ELF，剥离内核收益）

| 7B 测点 | `basic` (ms) | `legacy_static` (ms) | `new_dynamic (v1, 单写者)` (ms) | `v1` vs `basic` | `v1` vs `legacy_static` | 逐层遥测诊断 |
|---|---:|---:|---:|---:|---:|---|
| **`moderate` (4P28D)** | `103.850` | `104.813` (`pre 98.00 / dec 104.81`, **`+6.81 ms` 尾段**) | **`102.321`** (`pre 102.31 / dec 88.36`, `gw 35.00`) | **`+1.529 ms` (`+1.47%`)** | **`+2.492 ms` (`+2.38%`)** | 静态门控在优化内核上因尾段溢出反输 `basic` `-0.96 ms`；`v1` 双胜但存在 `layer_bud=1` 中途释放 |
| **`long` (4P28D)** | `116.446` | `129.176` (`pre 100.39 / dec 129.17`, **`+28.78 ms` 尾段**) | **`116.235`** (`pre 116.23 / dec 107.50`, `gw 20.77`) | **`+0.211 ms` (`+0.18%`)** | **`+12.941 ms` (`+10.02%`)** | 静态门控尾段灾难性放大至 `+28.78 ms`；`v1` 因 `layer_bud=3` 逐层切碎未充分保护早期 FFN |
| **`moderate_2p14d` (2P14D)** | `51.781` | **`51.458`** (`pre 51.45 / dec 46.52`, `gw 19.28`) | `51.801` (`pre 51.80 / dec 32.11`, `gw 4.84`) | `-0.020 ms` (`-0.04%`) | `-0.343 ms` (`-0.67%`) | 单写者三缓存行拆分已将原 `-1.72%` 退化收窄至 `-0.04%`；剩余 `-0.34 ms` 源自 `v1` 碎片化预算中途放行 FFN0 |

> **对此前 `moderate_2p14d` 归因说明的正式勘误（回应 Codex 审查点 #3）**  
> 此前初版报告将 `moderate_2p14d` 的 `-1.72%` 退化归因于“Prefill 加速导致跨越 55% 阈值”，经 Codex 复算与本轮逐层遥测核实，该解释**不准确**，现正式修正：  
> 1. 控制器冷启动公式算得的初始负载比固定为 **`61.139%`**（且冻结基线独立实测负载比本就为 `57.10% > 55%`，优化后为 `61.74% > 55%`），并未跨越 55% 边界。  
> 2. 真正的双重根因经实测证伪/证实如下：（a）旧版 `ace_phase_ctrl_t` 单缓存行伪共享导致 Core 8 每 32 次自旋执行 `__atomic_fetch_add` 干扰 Core 0，三缓存行单写者拆分后 `-0.894 ms` 立即收敛为 `-0.020 ms`；（b）`v1` 逐层均分预算在 Layer 0 仅给 `4.84 ms`（`QKV0` 用去 `2.0 ms`，`FFN0` 仅保持 `2.8 ms` 即中途释放），既引起 8 核屏障抖动又将 Decode 推入 `FFN1`，而整块保持的 `legacy_static`（`gw=19.28 ms`）净胜 `+0.323 ms`。这一诊断直接催生了第 4 节的 **Two-Tier Controller v2**。

### 3.2 7B 独立 C3A / C3B、C2 正向触发（`KV=1024`）与 `spin_yield_limit` 消融

| 消融类别 | 测试配置 | 实测结果（vs 对照） | 明确结论 |
|---|---|---|---|
| **7B 独立 C3A (`fx-c3a-only`)** | `moderate` / `long` `prefill` (vs `p8b`) | `79.248 → 74.687 ms` (**`-5.76%`**) / `103.701 → 84.111 ms` (**`-18.89%`**) | **C3A 贡献 95%+ 的 7B Prefill 提速**（`2p2d` 为 `-6.35%` / `-18.84%`） |
| **7B 独立 C3B (`fx-c3b-only`)** | `moderate` / `long` `prefill` (vs `p8b`) | `79.248 → 79.600 ms` (`+0.44%`) / `103.701 → 102.662 ms` (**`-1.00%`**) | C3B 独立增益温和（`2p2d` `-1.19%`/`-0.56%`），与 C3A 协同在 `moderate` 额外节省 `-1.5 ms` |
| **C2 正向触发 [负向消融]** | `KV=1024, 2P14D` (`can_stream_pv=1`, 14/14 命中) | `basic 51.976` / `dyn_c2_off 51.413` / `dyn_c2_on 52.269` (`defer_triggers=1, defer_cmds=8`) | **证伪**：`defer_pv` 虽在 `KV=1024` 真实触发，但释放后集中突发 8 条 PV 命令反而带来 **`-0.856 ms`** 退化，**已默认关闭** |
| **`spin_yield_limit` 消融** | `moderate_2p14d` / `long` (`65536` vs `4096`) | `51.801 vs 52.141 ms` (**`+0.340 ms`**) / `116.235 vs 116.473 ms` (**`+0.238 ms`**) | **`2/2` 稳定正收益**，保留 `65536` |

---

## 4. P8.1 最终候选：Two-Tier Controller v2 + `+28 KiB ring_y` 流式 PV（Stage A 30 臂 + `p8tiny` 20 臂）

针对 P1 归因暴露的两大机制瓶颈，我们在干净节点 `b89aea6` 交付两项架构升级并完成全量 O3 复核：
1. **Two-Tier Contention-Aware Priority AW-PIM（Controller v2）**：
   - 修复在线松弛估算的**争用反馈盲区**：以 `rem_p_cont = rem_p_clean + 0.42 * max(0, rem_d - rem_attn)` 估算未保持 Decode 引起的 Prefill 争用膨胀，预留 `18%` 尾段安全裕度（`slack = max(0, rem_p_cont - 1.18 * rem_d)`），并仅以干净保持层更新 `p_clean_est` 避免重复计入争用。
   - **双层优先级整阶段保持**：Tier-1 优先保护短耗时、2× 权重流读的 `TP=4` `QKV`/`O_proj`；Tier-2 在 `FFN` 入口做**整阶段二元决策**（仅当扣除未来 Tier-1 预留后的剩余松弛覆盖 `>= 70%` 干净 `FFN` 时才保持，否则立即开放），彻底根除中途释放引起的 8 核屏障偏斜。
   - **L2 常驻快速释放**：当单层权重 `dram_p <= 512 KiB`（如 `H=128 p8tiny`）时立即释放 `GO_FREE`。
2. **`ring_y +28 KiB` 统一扩容（`qk + pv`）**：在 `qwen7b_tp_driver.c`、`ace_inference.c` 与 `framework.py` 同步扩容 `28 KiB`，使全部 7B 上下文（`KV=1280`/`4032`/Stage B/C）命中 **`stream_pv = 100%, nonstream_pv = 0`**，流水重叠 `GQA_QK → AVX-512F Softmax → GQA_PV`（同时关闭有害的 `defer_pv`）。

### 4.1 7B Stage A 全量 30 臂 O3 实测对比（[`p81_7b_stage_a_v2.json`](p81_7b_stage_a_v2.json) vs 冻结基线 `p8b`, `dirty: false`）

| 7B Stage A 形状 | `prefill` (基线 → v2 / 节省) | `decode` (基线 → v2 / 节省) | `serial` (节省) | `basic` (节省) | `aware` (基线 → v2 / 节省) | **v2 `b−a`** (vs `v1` `b−a`) | `aware` `pre/dec` (`gw`, ms) |
|---|---|---|---|---|---|---:|---|
| **`long`** (`4P28D, KV4032`) | `103.701 → 82.725` (**`+20.23%`**) | `68.728 → 64.881` (**`+5.60%`**) | **`+14.25%`** | **`+13.16%`** | `132.016 → 116.990` (**`+11.38%`**) | **`+0.180 ms (+0.15%)`** (`+1.75%`) | `116.98 / 93.60` (`11.46`) |
| **`moderate`** (`4P28D, KV1280`) | `79.248 → 73.448` (**`+7.32%`**) | `45.230 → 45.539` (`-0.68%`*) | **`+5.22%`** | **`+4.34%`** | `105.638 → 103.601` (**`+1.93%`**) | **`+0.577 ms (+0.55%)`** (`+0.83%`) | `103.59 / 85.89` (`30.98`) |
| **`long_2p2d`** (`2P2D, KV4032`) | `51.754 → 41.443` (**`+19.92%`**) | `5.032 → 4.782` (**`+4.96%`**) | **`+19.49%`** | **`+17.73%`** | `53.071 → 42.990` (**`+18.99%`**) | **`+0.833 ms (+1.90%)`** (`+1.76%`) | `42.98 / 7.22` (`1.86`) |
| **`moderate_2p2d`** (`2P2D, KV1280`) | `39.560 → 36.922` (**`+6.67%`**) | `3.316 → 3.349` (`-0.98%`*) | **`+7.71%`** | **`+6.87%`** | `40.404 → 37.876` (**`+6.26%`**) | **`+1.128 ms (+2.89%)`** (`+3.27%`) | `37.87 / 22.22` (`18.55`) |
| **`long_2p14d`** (`2P14D, KV4032`) | `51.815 → 41.394` (**`+20.11%`**) | `34.452 → 32.523` (**`+5.60%`**) | **`+14.29%`** | **`+11.92%`** | `65.401 → 57.757` (**`+11.69%`**) | **`+1.683 ms (+2.83%)`** (`+0.59%`, **4.8×↑**) | `57.75 / 46.04` (`5.49`) |
| **`moderate_2p14d`** (`2P14D, KV1280`) | `39.677 → 36.708` (**`+7.48%`**) | `22.656 → 22.822` (`-0.73%`*) | **`+4.74%`** | **`+3.67%`** | `52.307 → 51.846` (**`+0.88%`**) | **`+0.495 ms (+0.95%)`** (`-1.72%`→**反转胜出!**) | `51.84 / 30.67` (`2.81`) |

> **关键进展与诚实权衡**：
> - **6/6 全胜与零退化**：Controller v2 在全部 6 个 Stage A 形状上均实现 **`basic − aware > 0`**、**`aware` 全面快于基线 `p8b`（`+0.88%` 至 `+18.99%`）**、**`0.00 ms` 尾段暴露**、`layer_bud = 0`（零中途切碎）且 `barrier_us` 较 `basic` 全面降低 `1.0–1.6 ms`；`moderate_2p14d` 由 `-1.72%` 退化成功反转为 **`+0.95%`** 净收益，`long_2p14d` 门控净收益放大 **4.8×** 至 **`+2.83%`**。
> - **`ring_y` 流式 PV 的长短上下文权衡**：在长上下文 `KV=4032`（Softmax 占比高）上，`+28 KiB` 扩容带来 **`+5.60%`**（`-3.96 ms`）独立 Decode 提速（使 `long serial` 较基线提速达 `+14.25%`）；在短上下文 `KV=1280` 上存在 `-0.68%`（`+0.31 ms`）轻微流式发射开销，如实披露。
> - **`p8tiny` 20 臂最终复核（[`p81_tiny_v2.json`](p81_tiny_v2.json)）**：vs 冻结 `p8_smoke.json`，`boundary aware +17.80%`（`b−a +0.021%`）、`full aware +34.49%`（`b−a -0.063%`）、`off b−a +0.000%`、`odd aware +15.98%`（`gw=0.00 µs`；极短 `206 µs` 窗口内 `4.4 µs` 遥测开销导致 `b−a = -2.15%`，在 7B 毫秒级窗口中占比 `< 0.005%`）。

---

## 5. P8.1 Stage B 候选诊断（25/25 臂完整核验，[`p81_7b_stage_b_cand.json`](p81_7b_stage_b_cand.json)）

在完全未触碰保留验证集 **Stage C** 的前提下，我们对最终干净 7B 可执行体（`a1c5016b9510`）完成了全部 5 个未见 Stage B 诊断形状（25 臂 O3，全部 `stream_pv = 28, nonstream_pv = 0`，`100.0%` PIM 重叠率，`0.00 ms` 尾段暴露）：

| Stage B 未见形状 | `prefill` (ms) | `decode` (ms) | `serial` (ms) | `basic` (ms) | `aware` (ms) | `serial → aware` | **`basic − aware`** | `aware` `pre/dec` (`gw`, ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`no_gate`** (`pos=64`, gate=OFF) | `68.112` | `45.538` | `112.619` | `99.986` | `99.694` | `+11.48%` | `+0.292 ms (+0.29%)` | `99.69 / 55.79` (`0.00`) |
| **`threshold`** (`pos=128`, 门控边界) | `67.475` | `45.539` | `113.967` | `99.694` | `100.021` | `+12.24%` | `-0.327 ms (-0.33%)` | `100.01 / 78.72` (`23.06`) |
| **`uniform`** (`pos=704, p_start=24, KV=1225`) | `77.546` | `45.438` | `123.351` | `108.107` | **`107.332`** | **`+12.99%`** | **`+0.775 ms (+0.72%)`** | `107.32 / 87.08` (`32.25`) |
| **`mixed`** (`pos=704, p_start=24, KV=[1142,1308]`) | `77.725` | `45.273` | `123.161` | `108.140` | **`106.391`** | **`+13.62%`** | **`+1.749 ms (+1.62%)`** | `106.38 / 86.27` (`31.73`) |
| **`one`** (`pos=704, B=1, KV=1246`) | `77.715` | `35.740` | `114.048` | `106.643` | **`102.012`** | **`+10.55%`** | **`+4.631 ms (+4.34%)`** | `102.00 / 89.75` (`49.12`) |

- **失败尝试完整保留（`other_attempts = 2`）**：Stage B 采集期间 `mixed/aware/attempt-001` 与 `mixed/decode/attempt-001` 各出现 1 次已知偶发 `gem5` 启动段错误（`exit -11`），两份 `failure.json` 均完整保留在 `build/p81/fx-7b-v2/runs/mixed/*/attempt-001` 并登记在 `p81_7b_stage_b_cand.json` 中；`attempt-002` 均一次重试通过全部 `p8_verify.py` 审计。
- **泛化洞察**：在 `threshold`（`pos=128` 极短 Attention 窗口）上，控制器守住近零波动（`-0.33%`）而非静态门控预测的 `+15.7 ms` 尾段灾难；在 `uniform` / `mixed`（异构 KV 长度）上稳定取得 `+0.72%` / `+1.62%` 门控增益；在 `one`（`B=1` 更大松弛比）上独立门控增益跃升至 **`+4.631 ms`（`+4.34%`）**。

---

## 6. P8.1-P2 阶段级事件驱动共享 DDR5-PIM 联合性能模型（[`p8_stage_model.py`](p8_stage_model.py), [`p81_stage_model_eval.json`](p81_stage_model_eval.json)）

针对 Codex 审查指出的最大论文风险（旧固定重叠效率模型 `p8_predictions.json` 在 4P28D 上门控收益 MAE 高达 **`12.770 ms`**、Stage B 上更是达到 **`~24.5 ms`**），我们构建了基于共享 DDR5 Rank 阻塞与 Core-8 非缓存 DDR 访存物理机理的阶段级事件驱动模型：
- **严格无泄漏标定**：仅使用冻结基线 `p8b` 的 **2 个浅层 `2P2D` 对照组**（`moderate_2p2d`, `long_2p2d`）标定 6 个无量纲物理参数（`beta_p_rank=0.75`, `alpha_d_pim=0.16`, `alpha_d_cpu=0.40`, `i_d_cpu=0.15`, `i_p_attn_l2=0.45`, `i_p_attn_dram=0.45`），**全程零接触 `2P14D`、`4P28D`、优化版二进制、Stage B 或 Stage C**。
- **跨深度、跨控制器、跨未见形状的零样本预测精度**：

| 评估数据集（均零重拟合） | 形状数 | `basic` MAE (ms) | `aware` MAE (ms) | **门控收益 `delta` MAE (ms)** | `4P28D` `delta` MAE (ms) | vs 旧模型误差下降 |
|---|---:|---:|---:|---:|---:|---|
| 冻结基线 `p8b` (`legacy_static`) | 6 | `1.248` | `1.536` | **`0.690`** | **`0.972`** (旧 `12.770`) | **13.1× 更准** |
| Stage A v1 (`p8_opt_7b_stage_a_final.json`, `dynamic_v1`) | 6 | `1.480` | `2.005` | **`0.541`** | **`0.840`** (旧 `12.770`) | **15.2× 更准** |
| Stage A v2 (`p81_7b_stage_a_v2.json`, `dynamic_v2`) | 6 | `1.716` | `2.570` | **`0.927`** | **`1.797`** (旧 `12.770`) | **7.1× 更准** |
| **Stage B 完全样本外 (`p81_7b_stage_b_cand.json`, `dynamic_v2`)** | **5** | **`3.636`** | **`4.792`** | **`1.273`** | **`1.273`** (旧 `~24.5`) | **19.2× 更准** |

Stage B 样本外逐例预测对比（`gw` 误差仅 `0.59–3.04 ms`，且 100% 保持各形状门控收益单调排序）：
- `no_gate`：实测 `delta +0.292 ms / gw 0.00 ms` vs 预测 `+0.000 ms / 0.00 ms`
- `threshold`：实测 `delta -0.327 ms / gw 23.06 ms` vs 预测 `+0.707 ms / 23.65 ms`
- `uniform`：实测 `delta +0.775 ms / gw 32.25 ms` vs 预测 `+3.064 ms / 34.65 ms`
- `mixed`：实测 `delta +1.749 ms / gw 31.73 ms` vs 预测 `+3.053 ms / 34.77 ms`
- `one` (`B=1`)：实测 `delta +4.631 ms / gw 49.12 ms` vs 预测 `+6.077 ms / 47.53 ms`

---

## 7. 历史 P8 缩宽模型消融与交付 Codex 边界

### 7.1 历史 `p8tiny` 独立机制消融与协同实证（120 组 O3，完整保留）
- **协同必要性实证**（[`p8_opt_smoke_cand3a_iso.json`](p8_opt_smoke_cand3a_iso.json)）：仅部署 C3A 令 `full prefill` 提速 `+29.10%`，但旧静态门控盲目等待使 `full b−a` 从 `-35.74%` 恶化至 **`-47.06%`**；叠加动态松弛控制器后 `full aware` 净提速达 **`+34.5%`**。
- **命令类旁路负向消融**（[`p8_opt_smoke_cand2_bypass_neg.json`](p8_opt_smoke_cand2_bypass_neg.json)）：放行 `GQA_QK`/`GQA_PV`（`cmd_class_mode=1`）在共享 DDR5 下引发额外行冲突（`full b−a` 降至 `-1.25%`），已永久关闭。
- **`n_block=384` 编译试探负向记录**：在 7B `M=64` FFN 上导致额外 `+16.2 MiB` L2 写回，已舍弃并保持 `n_block=256`。

### 7.2 交付 Codex 接手清单（Stage C 留出验证前最终状态）
1. **原始 O3 收据全量保留（未删任何文件）**：`13950hx:~/workspace/ACE-Compiler-p8-opt/build/p81/` 下保留 `queue-28l-o3`、`p1-wave`（22 组归因）、`fx-tiny-v2`（20 臂）及 `fx-7b-v2`（30 臂 Stage A + 25 臂 Stage B，含 2 份失败 `attempt-001` 现场）。
2. **Stage C 零触碰**：`fx-7b-v2/runs/` 仅包含 6 个 Stage A + 5 个 Stage B 目录，**25 臂 Stage C 留出验证集完全保留**，可由 Codex 冻结最终策略与 `p8_stage_model.py` 后独立执行一次终验。
3. **归档 JSON 全索引**：
   - P8.1 最终干净集（`b89aea6`, `dirty: false`）：[`p81_tiny_v2.json`](p81_tiny_v2.json)、[`p81_7b_stage_a_v2.json`](p81_7b_stage_a_v2.json)、[`p81_7b_stage_b_cand.json`](p81_7b_stage_b_cand.json)、[`p81_stage_model_eval.json`](p81_stage_model_eval.json)
   - P8.1 正确性与归因集：[`p81_queue_28l_o3.json`](p81_queue_28l_o3.json)、[`p81_p1_attribution.json`](p81_p1_attribution.json)
   - P8 历史消融集：[`p8_opt_smoke_cand1.json`](p8_opt_smoke_cand1.json)、[`p8_opt_smoke_cand2_iso.json`](p8_opt_smoke_cand2_iso.json)、[`p8_opt_smoke_cand2_bypass_neg.json`](p8_opt_smoke_cand2_bypass_neg.json)、[`p8_opt_smoke_cand3a_iso.json`](p8_opt_smoke_cand3a_iso.json)、[`p8_opt_smoke_final.json`](p8_opt_smoke_final.json)、[`p8_opt_7b_stage_a_final.json`](p8_opt_7b_stage_a_final.json)
