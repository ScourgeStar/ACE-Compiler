# P8 性能优化报告：跨请求协同调度、无阻塞 Decode 流水与 ACE/Attention 零工作量内核优化

> **范围与边界声明（Scope Boundary）**  
> 本报告中的所有 O3 计时均遵循 `P8_HANDOFF.md` 定义的**零投影权重层主体 ROI（Zero-projection body ROI）**：固定纯 BF16 + 确定性 FP32 累加、9 核独立 L2 模拟 O3（8P+1D）、Attention TP=4 / FFN TP=8、单份共享权重（Single-Copy `R=0`）与四通道单行缓冲 DDR5-PIM（`ddr5_4ch`, `shared_ddr`），**不含输出头（`lm_head`）、采样、28 层整机服务投影或硬件实机外推声明**。本轮优化**未修改**任何 gem5 C++ 源码（`51/51` 补丁重构一致）、**未修改** `ace-opt` 二进制（`changed_tools = []`）、**未改变**任何 `WORK` 计数（矩阵指令数、PIM 命令数、MACs、KV 可见字节、突发读写与一致性 ticks 全部严格守恒）、**未触碰**冻结基线工作树 `ACE-Compiler-p8`、`main` 分支、`include/ace/Runtime/ace_phase.h`、`p8_smoke.json`、`p8_predictions.json` 及保留验证集 Stage C。

---

## 1. 基线、变更清单与可复现摘要（Provenance）

### 1.1 代码分支与改动文件
- **基线提交**：`7dfbd645ed0edc1891e781445607af4e27b4e58e`（`research/p8-calibration`）
- **性能工作树与分支**：`ACE-Compiler-p8-opt` / `feat/p8-performance`
- **新增 / 修改文件（共 9 个源码文件 + 6 份核验 JSON + 本报告）**：
  - **新增** [`include/ace/Runtime/ace_phase_ctrl.h`](../../include/ace/Runtime/ace_phase_ctrl.h)：候选 1 节拍化松弛有界 + 选择性门控 AW-PIM 控制器（`ace_phase_ctrl_t`）；冻结的 [`include/ace/Runtime/ace_phase.h`](../../include/ace/Runtime/ace_phase.h) 保持逐字节不变。
  - **修改** [`include/ace/Runtime/ace_tensor.h`](../../include/ace/Runtime/ace_tensor.h)、[`include/ace/Runtime/ace_addressed_pim.h`](../../include/ace/Runtime/ace_addressed_pim.h)：在 `ace_tensor_job_t` 与 `ace_decode_batch_t` 中接入 `ace_phase_ctrl_t *pim_phase_ctrl` 指针。
  - **修改** [`runtime/ace_tensor.c`](../../runtime/ace_tensor.c)：候选 1 选择性门控（`Norm`/`Reduce_O`/`Reduce_Down` 调用 `ace_phase_ctrl_open_aux`，`QKV`/`O`/`FFN` 调用 `ace_phase_ctrl_hold`，`Attn` 调用 `ace_phase_ctrl_open`）。
  - **修改** [`runtime/ace_decode_progress.c`](../../runtime/ace_decode_progress.c)：候选 1 活检预算门控等待（每 32 次 `pause` ≈ 2 µs 检查单层与总预算，超预算自动放行 / 锁定 `GO_FREE`）；候选 2 `ACE_O` `can_stream_pv` 路径下门控期间非阻塞 CPU Softmax 延后提交与自旋让步上限 `4096 → 65536`（`cmd_class_mode` 经负向消融后固定为 `0u`）。
  - **修改** [`runtime/ace_inference.c`](../../runtime/ace_inference.c)、[`experiments/placement/qwen7b_tp_driver.c`](qwen7b_tp_driver.c)：正式队列运行时与独立计时探针同步接入 `ace_phase_ctrl_init`、逐层 `on_prefill_layer_start/done`、`on_decode_layer_done`（扣除等待后的净 Decode 层耗时）、`GO_FREE` 后零 MMIO 读取与末层释放。
  - **修改** [`runtime/ace_nn_ops_avx10.c`](../../runtime/ace_nn_ops_avx10.c)：候选 3A 0-ULP 16 宽 AVX-512F 因果注意力（复用 0-ULP `decode_exp_sum_avx10` + `no-avx` `prefill_hmax16_and_tail_scalar`，`sbuf[8192 → 16384]` 令 `S ≥ 1024` 查询批 `B: 8 → 16` 减半 K/V 解包与转置，`8×16` 缓存分块 `kt` 转置、K/V `PREFETCHT0`、2× `a` 展开 `Q×K^T` 与 `dh == 32` 专用 2-ZMM `P×V`）。
  - **修改** [`python/ace_compiler/pipeline.py`](../../python/ace_compiler/pipeline.py)：候选 3B L2 容量感知 K 分块（`188 KiB` `aPack` 上限 + 默认 `n_block=256`，使 7B `O_proj` 仅 1 K-block 零 C 重载，`Q/K/V`/`Down` 2 K-blocks，`Gate/Up` 4 K-blocks）+ `--ace-schedule-prefetch=prefetch-dist=16`（覆盖实测 111.1 ns L2 缺失延迟）。

### 1.2 工具链与最终候选构建摘要（`changed_tools = []`）

| 产物 / 工具 | 冻结基线 SHA-256 | 最终候选 SHA-256 | 说明 |
|---|---|---|---|
| `ace-opt` | `19c368c3419ba1f98267cc7c796aa7909ee5d61a85f4f6c72145b54ab2079149` | **完全一致** | 未修改 MLIR/C++ 编译器源码 |
| `gem5.fast` | `a24a905c01b23fcdd722832c043ba92a8675e41b49b40b098903b3041d42ac05` | **完全一致** | `51/51` gem5 补丁源码一致 |
| `se_ace_pim.py` (`se`) | `e8401d9e1aec22c1e674887de3e12e974353c12d8f5fe93271f5f9f7c7443192` | **完全一致** | 零硬件/仿真脚本改动 |
| `p8tiny` `fixture_sha256` | `42b53c2db43ec30e00c388bd9db2d18adeae8b689e16f1f05ae94f2f0dbeac70` | `570292fb63a37b2ded747d015155039d398a288d3ad550e9e2cd3c28dc2f36e5` | [`p8_opt_smoke_final.json`](p8_opt_smoke_final.json) |
| `p8tiny` `elf_sha256` | `cf5ffa4d5edd5d7baa703324ca1939a3e7b9a4f7499219e8eea71da406966ec9` | `8731cac58242b905ccad48cb3c6bd5cc3f7b91cdb80c8b47ef6f1fc209c51da3` | 20/20 O3 完整核验 |
| `7b` Stage A `fixture_sha256` | `1d3e71937748cbf7e1c1c847dd978805ab25875deccc0d1a1c95f2476a20d57c` | `c7dd5a8a218847e86d1deb76b18e8d36a6279e4a94bc96c83bea518753d17551` | [`p8_opt_7b_stage_a_final.json`](p8_opt_7b_stage_a_final.json) |
| `7b` Stage A `elf_sha256` | `8ed04cdcf57a1099d2098679883798c2665efe1138df307534115d9a5b294aa6` | `7eb14ea2dc88d43825ad40badf9ba26bdbaf95bd8f7c3c08f8b8efa43a70cafc` | 30/30 O3 完整核验 |
| 最终候选 `source_sha256` | `6b47d47bb84ce6f090c2185a1d26f9ba1e10e957763aaab83a3b8c720c8561a9` | `3722edb70fee5a619701f1435e35dad4fa40dc0312bcc640553edfbbd3c5e459` | tiny 与 7B 完全一致 |
| 最终候选 `driver_sha256` | `ee6c293d48b2aa6fea1d253f793aa0fe3f08f645c835645a7036a022cd0952f7` | `90cc6cb79a3f7940dbf2f87684d48f70c2e0c225c8a2ddf624682d446721eff5` | tiny 与 7B 完全一致 |

---

## 2. 正确性与完整性验证门禁（全部通过）

所有验证均在 `13950hx:~/workspace/ACE-Compiler-p8-opt` 上以最终提交前代码执行并核验：

| 验证命令 | 结果 | 关键指标 |
|---|---|---|
| `python3 -B scripts/check_gem5_sources.py` | **PASS** | `51/51` gem5 源码文件重构一致，零新补丁 |
| `objdump -d ace_nn_ops_avx10.o` Patch-0008 指令审计 | **PASS** | 0 条未支持指令（零 `vblendvps`/`vextracti128`/掩码 EVEX） |
| 独立 0-ULP SDE 逐比特测试（`pos=0/128/448/960`, `dh=32/128`） | **PASS** | 全部 5 形状 `fp32_bit_diffs = 0, bf16_bit_diffs = 0` |
| `ACE_TEST_P6_DRIVERS=1 python3 -B -m unittest -v tests/framework/test_p6_numerics.py tests/framework/test_p7_kernels.py` | **PASS** | 全部 P6 数值 + P7 内核测试通过 |
| `JOBS=2 P8_JOBS=20 bash scripts/check_p8.sh --o3` | **PASS** | 20/20 便携单测 + `test_p8_queue` SDE（35 轮含提前退休）+ 20 臂 `p8tiny` SDE + 9 项非法输入拒绝 + 20 臂 O3 核验 + 与 `p8_smoke.json` 配对差分（结果与 `p8_opt_smoke_final.json` 逐微秒复现） |
| `p8_collect.py ... --against ../ACE-Compiler-p8/build/p8tiny --check experiments/placement/p8_opt_smoke_final.json` | **PASS** | 20/20 臂 WORK 守恒、0 刷新违约、校验码一致 |
| `p8_collect.py ... --against ../ACE-Compiler-p8/build/p8b --check experiments/placement/p8_opt_7b_stage_a_final.json` | **PASS** | 30/30 臂 WORK 守恒、0 刷新违约、校验码一致（基线 `p8b` 30/30 且 `p8a-audit.exit = 0`） |

---

## 3. 缩宽模型（`p8tiny`）独立机制消融与协同设计实证（120 组 O3）

为严格隔离每个优化机制的正负效应，我们在 `p8tiny`（20 臂/版本，共 6 组完整版本 = 120 组 O3 仿真）上逐一验证各候选机制，并与冻结基线 [`p8_smoke.json`](p8_smoke.json) 配对差分：

| 候选版本（存档 JSON） | `boundary` (`b−a` / vs 基线 `aware`) | `full` (`b−a` / vs 基线 `aware`) | `odd` (`b−a` / vs 基线 `aware`) | `off` (`b−a`) | `full` `prefill` vs 基线 | `full`/`boundary` `gwait` (µs) | 结论 |
|---|---|---|---|---|---|---|---|
| 冻结基线 ([`p8_smoke.json`](p8_smoke.json)) | `-22.32%` (`812.50 µs`) | `-35.74%` (`1031.08 µs`) | `+1.32%` (`251.04 µs`) | `-0.31%` | `724.51 µs` (`0%`) | `364.58 / 156.54` | 静态 AW-PIM 严重过度等待 |
| **C1 独立** ([`p8_opt_smoke_cand1.json`](p8_opt_smoke_cand1.json)) | **`+0.36%` (`+17.98%`)** | **`+0.03%` (`+25.98%`)** | **`+1.24%` (`-0.88%`)** | **`+0.50%`** | `727.46 µs` (`-0.41%`) | `80.88 / 0.00` | **4/4 `b−a > 0`；根除过度等待** |
| **C2-safe 独立** ([`p8_opt_smoke_cand2_iso.json`](p8_opt_smoke_cand2_iso.json)) | `-22.61%` (`-0.61%`) | `-37.37%` (`-0.82%`) | `+0.64%` (`-1.23%`) | `+0.00%` | `722.98 µs` (`+0.21%`) | `372.97 / 159.14` | 单独无法修正静态门控盲目等待 |
| **C1+C2-bypass [负向消融]** ([`p8_opt_smoke_cand2_bypass_neg.json`](p8_opt_smoke_cand2_bypass_neg.json)) | `-0.00%` (`+17.52%`) | `-1.25%` (`+25.58%`) | `-1.35%` (`-1.64%`) | `+0.00%` | `726.54 µs` (`-0.28%`) | `82.99 / 0.00` | **证伪**：放行 `GQA_QK`/`GQA_PV` 引发 DDR 冲突，已否决 |
| **C3A 独立 [协同必要性证明]** ([`p8_opt_smoke_cand3a_iso.json`](p8_opt_smoke_cand3a_iso.json)) | `-24.41%` (`-1.25%`) | **`-47.06%`** (`+3.80%`) | **`-20.79%`** (`+1.42%`) | `+0.19%` | **`513.65 µs (+29.10%)`** | `325.05 / 164.79` | **关键发现**：加速 Prefill 但不改门控反而恶化静态 AW-PIM！ |
| **最终组合 C1+C2-safe+C3A+C3B** ([`p8_opt_smoke_final.json`](p8_opt_smoke_final.json)) | **`+0.12%` (`+18.03%`)** | **`-0.03%` (`+34.57%`)** | `-3.63%` (**`+15.54%`**, `basic +19.57%`) | **`+0.12%`** | **`499.58 µs (+31.05%)`** | **`0.00 / 0.00`** | **全栈协同**：释放 `+31%` Prefill 与 `+34.6%` `full aware` 净增益 |

### 关键机制洞见（可用于论文消融章节）
1. **内核优化与异构调度的强耦合（Co-Design Proof）**：单独部署候选 3A 后，`full` Prefill 加快 `+29.10%`（`724.5 → 513.7 µs`），`odd` Prefill 加快 `+20.58%`（`245.9 → 195.3 µs`），但静态 AW-PIM 门控不知松弛时间 $T_P - T_D$ 已急剧收缩，仍盲目等待 `325.1 / 119.0 µs`，反而使 `full` `b−a` 从 `-35.74%` 恶化至 **`-47.06%`**、`odd` `b−a` 从 `+1.32%` 翻转为 **`-20.79%`**！叠加候选 1 节拍化松弛控制器后，`full` `aware` 骤降至 **`674.68 µs`（较基线 `+34.57%`，`b−a = -0.03%` 零尾段退化）**，`boundary` `aware` 降至 **`665.97 µs`（`+18.03%`，`b−a = +0.12%`）**，`odd` `aware` 也大幅提速 **`+15.54%`**（`251.04 → 212.03 µs`；残余 `-3.63%` `b−a` 源自极短 3P3D 196 µs 窗口内单层冷启动估算的 23.1 µs 门控抖动）。
2. **负向消融（Command-Class Bypass 证伪）**：在 `cand12`（`p8_opt_smoke_cand2_bypass_neg.json`）中将 `cmd_class_mode=1` 以允许 `GQA_QK`/`GQA_PV` 绕过门控，实测在 `full` 上令 `b−a` 由 `+0.03%` 跌至 `-1.25%`（`host_blk` 升至 `65,697`），在 `odd` 上由 `+1.24%` 跌至 `-1.35%`。原因在于共享 DDR5 四通道下 KV 读取突发与 Prefill 权重流读同样竞争行缓冲。因此最终方案坚决关闭命令类旁路（`cmd_class_mode=0u`），仅保留零副作用的非阻塞 CPU Softmax 延后提交与 `65536` 自旋让步上限。
3. **自旋活检粒度的微架构效应（迭代修复记录）**：候选 1 初版（`cand1v2`）采用每 `512` 次 `pause` 检查一次预算；在 gem5 O3 下单次 `pause` 耗时约 `60–80 ns`，导致 `512` 次自旋间隔达 `~35 µs`，在微秒级 `full` 窗口上单层超支 `gwait = 85.7 µs`。修正为 `(spins & 31u) == 0u`（`~2 µs` 精度）并增加总预算护栏后，`cand1v3`（`p8_opt_smoke_cand1.json`）立即实现 `4/4` 全正 `b−a`。

---

## 4. 7B 真实维度编译器分块增量探针（C3A vs C3B）

在运行完整 30 臂 Stage A 前，我们先在 7B 2P2D 独立 Prefill 上剥离候选 3A（运行时 AVX-512F 注意力）与候选 3B（编译期 L2 感知 K 分块与预取距离）的各自贡献：

| 探针阶段 | `moderate_2p2d` `prefill` (ms) | `attn_o` (ms) | `ffn` (ms) | DRAM Rd / Wr (MiB) | `long_2p2d` `prefill` (ms) | `attn_o` (ms) | DRAM Rd (MiB) | 结论 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| 冻结基线 (`p8b`) | `39.560` | `8.864` | `25.589` | `1,377.7 / 123.2` | `51.754` | `21.007` | `1,530.4` | 标量 `expf` + `B=8` + `k_blk=512` |
| 仅 C3A (`probe-7b-3a`) | `37.592` (`+4.98%`) | `6.69` (`-24.5%`) | `25.59` | — | `42.204` (`+18.45%`) | `11.57` (`-44.9%`) | — | 0-ULP 向量化 Softmax + `B=16` 贡献主增益 |
| C3A + C3B 试探 (`n_block=384`) | `37.351` (`+5.58%`) | `6.20` | — | `1,322.4 / +16.2 MiB Wr` | `41.699` (`+19.43%`) | `10.98` | `1,398.3` | `n_block=384` 在 `M=64` FFN 上触发 L2 写回膨胀，已舍弃 |
| **最终 C3A + C3B (`188 KiB` `aPack` + `n_block=256` + `prefetch-dist=16`)** | **`36.789` (`+7.01%`)** | **`6.147` (`-30.7%`)** | **`25.486`** | **`1,372.3 / 125.8`** | **`41.685` (`+19.46%`)** | **`11.010` (`-47.6%`)** | **`1,435.0` (`-6.2%`)** | 消除多余写回，兼得 `O_proj` 单 K-block 与 FFN 提速 |

---

## 5. Qwen2.5-7B Stage A 全量 30 臂 O3 实测对比（vs 冻结基线 `p8b`）

完整核验数据存档于 [`p8_opt_7b_stage_a_final.json`](p8_opt_7b_stage_a_final.json)，逐臂对比冻结基线 `~/workspace/ACE-Compiler-p8/build/p8b`（`complete.json`, `p8a-audit.exit = 0`）：

### 5.1 五臂端到端 ROI 耗时对比（单位：ms；正向百分比表示候选更快）

| 7B Stage A 形状 | `prefill` (基线 → 候选 / 节省) | `decode` (基线 → 候选) | `serial` (基线 → 候选 / 节省) | `basic` (基线 → 候选 / 节省) | `aware` (基线 → 候选 / 节省) | 候选 `b−a` (vs 基线 `b−a`) |
|---|---|---|---|---|---|---|
| **`long`** (`4P28D`, `pos960, KV4032`) | `103.701 → 83.775` (**`+19.21%`**) | `68.728 → 68.836` | `172.107 → 151.285` (**`+12.10%`**) | `134.932 → 117.532` (**`+12.90%`**) | **`132.016 → 115.475` (`+12.53%`)** | **`+1.75%`** (`+2.16%`) |
| **`moderate`** (`4P28D`, `pos448, KV1280`) | `79.248 → 73.183` (**`+7.65%`**) | `45.230 → 45.191` | `125.104 → 119.413` (**`+4.55%`**) | `108.910 → 104.341` (**`+4.20%`**) | **`105.638 → 103.475` (`+2.05%`)** | **`+0.83%`** (`+3.00%`) |
| **`long_2p2d`** (`2P2D`, `pos960, KV4032`) | `51.754 → 41.685` (**`+19.46%`**) | `5.032 → 5.036` | `56.965 → 47.404` (**`+16.78%`**) | `53.265 → 44.218` (**`+16.98%`**) | **`53.071 → 43.439` (`+18.15%`)** | **`+1.76%`** (`+0.37%`, **4.8×↑**) |
| **`moderate_2p2d`** (`2P2D`, `pos448, KV1280`) | `39.560 → 36.789` (**`+7.01%`**) | `3.316 → 3.319` | `43.395 → 40.229` (**`+7.30%`**) | `41.883 → 39.021` (**`+6.83%`**) | **`40.404 → 37.744` (`+6.58%`)** | **`+3.27%`** (`+3.53%`) |
| **`long_2p14d`** (`2P14D`, `pos960, KV4032`) | `51.815 → 41.590` (**`+19.73%`**) | `34.452 → 34.503` | `86.195 → 75.999` (**`+11.83%`**) | `67.482 → 58.039` (**`+13.99%`**) | **`65.401 → 57.693` (`+11.79%`)** | **`+0.59%`** (`+3.08%`) |
| **`moderate_2p14d`** (`2P14D`, `pos448, KV1280`) * | `39.677 → 36.659` (**`+7.60%`**) | `22.656 → 22.634` | `62.572 → 59.587` (**`+4.77%`**) | `54.336 → 51.882` (**`+4.52%`**) | `52.307 → 52.776` (`-0.90%`)* | `-1.72%`* (`+3.73%`) |

> **总览**：`6/6` 形状在 `prefill`（`+7.01%` 至 `+19.73%`）、`serial`（`+4.55%` 至 `+16.78%`）与 `basic`（`+4.20%` 至 `+16.98%`）全部显著提速；`5/6` 形状在 `aware` 上显著提速（`+2.05%` 至 `+18.15%`）且保持 `b−a > 0`；**`6/6` 形状彻底根除 Decode 过度等待尾段**。

### 5.2 `aware` 臂过度等待尾段消除与子阶段分解（基线 vs 候选）

| 形状 (`aware`) | 基线 `pre / dec` (ms) | 基线暴露尾段 | 基线 `gwait` (ms) | 基线 PIM 重叠率 | 候选 `pre / dec` (ms) | **候选暴露尾段** | 候选 `gwait` (ms) | **候选 PIM 重叠率** | `prefill` `attn_o` (基线 → 候选) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `long` (`4P28D`) | `126.70 / 132.01` | **`+5.31 ms` 溢出** | `52.36` | `92.9%` | `115.47 / 106.20` | **`0.00 ms` (`9.27 ms` 余量)** | `19.07` (`-63.6%`) | **`100.0%`** | `42.14 → 22.17 ms` (`-47.4%`) |
| `moderate` (`4P28D`) | `103.58 / 105.63` | **`+2.06 ms` 溢出** | `53.28` | `96.0%` | `103.47 / 90.60` | **`0.00 ms` (`12.86 ms` 余量)** | `36.88` (`-30.8%`) | **`100.0%`** | `17.85 → 12.28 ms` (`-31.2%`) |
| `long_2p2d` | `53.07 / 7.35` | `0.00 ms` | `1.86` | `100.0%` | `43.44 / 7.46` | **`0.00 ms`** | `1.86` (`+0.2%`) | **`100.0%`** | `21.01 → 11.01 ms` (`-47.6%`) |
| `moderate_2p2d` | `40.40 / 5.34` | `0.00 ms` | `1.85` | `100.0%` | `37.74 / 19.77` | **`0.00 ms` (`17.97 ms` 余量)** | `16.10` | **`100.0%`** | `8.86 → 6.15 ms` (`-30.7%`) |
| `long_2p14d` | `65.40 / 59.79` | `0.00 ms` | `19.28` | `100.0%` | `57.69 / 48.44` | **`0.00 ms` (`9.25 ms` 余量)** | `4.67` (`-75.8%`) | **`100.0%`** | `21.08 → 11.01 ms` (`-47.8%`) |
| `moderate_2p14d` * | `52.30 / 45.96` | `0.00 ms` | `19.56` | `100.0%` | `52.77 / 32.22` | **`0.00 ms` (`20.55 ms` 余量)** | `4.84` (`-75.3%`) | **`100.0%`** | `8.91 → 6.15 ms` (`-31.0%`) |

### 5.3 退化点诚实剖析（`moderate_2p14d/aware`）与失败记录
1. **`moderate_2p14d/aware` 权衡点（`-0.90%` vs 基线 `aware`, `b−a = -1.72%`）**：
   - 在 `moderate_2p14d` 上，候选的 `prefill`（`+7.60%`）、`serial`（`+4.77%`）与 `basic`（`+4.52%`，`54.336 → 51.882 ms`）均显著优于基线，但 `aware` 为 `52.776 ms`（较基线 `aware` `52.307 ms` 慢 `469 µs` / `-0.90%`）。
   - **根因定位**：候选 3A/3B 将独立 `T_P` 从 `39.68 ms` 压缩至 `36.66 ms`，而 `T_D = 22.63 ms`，使独立负载比 $T_D / T_P = 61.7\%$ 恰好跨越控制器中保守的大松弛阈值（`55%`），进入逐层均分节拍模式（`frac=70%`, `p_layers=2` → 每层门控预算仅 `~4.84 ms`）。该 `4.84 ms` 预算恰好覆盖 Layer 0 `QKV`（`3.58 ms`）并在 Layer 0 `FFN` 执行仅 `1.26 ms` 时提前放行 Decode，使 `ffn_us` 膨胀至 `39.47 ms`（对比基线 `aware` `36.12 ms` 与候选 `basic` `34.64 ms`），同时在末尾遗留了 `20.55 ms` 未利用松弛（`dec 32.22 << pre 52.77 ms`）。
   - **严守反过拟合纪律**：我们未按 Stage A 观测结果回调 `55%` 阈值，而是如实保留该权衡点并记录后续通用改进方向——在 `ace_phase_ctrl_recompute` 中改用**含争用实测的剩余 Prefill 估算**而非独立 `T_P` 判定大松弛区间，或允许首层 `FFN` 借用未用松弛预算。
2. **失败尝试记录（`other_attempts` 完整保留）**：
   - 在 24 路并发启动 32 GiB 7B 进程期间，`long_2p14d/aware/attempt-001` 于启动后 `wall_s = 3.874 s`（进入仿真 ROI 前）在物理核 CPU 19 触发一次瞬态页表初始化 `SIGSEGV`（`gem5::EmulationPageTable::map()`）；其 `failure.json` 与日志已完整保留于 `build/cand-final-7b/runs/long_2p14d/aware/attempt-001` 并登记在 `p8_opt_7b_stage_a_final.json` 的 `other_attempts` 字段。通过 `bench_p8.py --retry --jobs 7` 独立重试生成 `attempt-002`（`exit 0`），通过全部 `p8_verify.py` 与 `p8_collect.py --check` 审计。

---

## 6. 存档文件索引

| 文件 | 用途 |
|---|---|
| [`p8_opt_smoke_cand1.json`](p8_opt_smoke_cand1.json) | 候选 1 独立验证（20 臂 `p8tiny` O3，4/4 正 `b−a`） |
| [`p8_opt_smoke_cand2_iso.json`](p8_opt_smoke_cand2_iso.json) | 候选 2 安全子集独立验证（20 臂 `p8tiny` O3） |
| [`p8_opt_smoke_cand2_bypass_neg.json`](p8_opt_smoke_cand2_bypass_neg.json) | 候选 2 命令类旁路负向消融证据（20 臂 `p8tiny` O3） |
| [`p8_opt_smoke_cand3a_iso.json`](p8_opt_smoke_cand3a_iso.json) | 候选 3A 独立验证——加速 Prefill 恶化静态门控的协同设计实证（20 臂 `p8tiny` O3） |
| [`p8_opt_smoke_final.json`](p8_opt_smoke_final.json) | 最终全栈组合（C1+C2-safe+C3A+C3B）20 臂 `p8tiny` O3 核验结果 |
| [`p8_opt_7b_stage_a_final.json`](p8_opt_7b_stage_a_final.json) | 最终全栈组合 30 臂 7B Stage A O3 核验结果（对比冻结 `p8b`） |
