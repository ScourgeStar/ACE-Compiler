# P94/P95 Unified Compiler–Microarchitecture Co-Optimization & Locked-Hardware Joint Makespan

This directory contains the reproducible compiler-microarchitecture co-optimization drivers, simulator patch, target-binding verifier hooks, and archived verification receipts for **ACE v1.15 Prefill + Shared-DDR5 DIMM-PIM Decode** on Qwen2.5-7B geometry.

## Current entry point and historical timings

See [P96](../p96/README.md) for the standard paired-TP8 model entry, corrected K scratch placement, measurements from the rebuilt guest and same-machine B0 comparison. Files under `results/` here preserve P94/P95 history. Guest `bc0e5a9c…` predates the change in Decode ticket accounting and the K scratch fix. Its timings describe that executable. The current driver accepts `cross` as the compiled fixed-QoS0 default and keeps `cross00` as the legacy uninstrumented control.

## 1. Unified Binding Contract

Every compiled bundle produced by `ace_compiler.p94_coopt.build_p94_variant` binds four artifacts into one verifiable contract checked by `python -m ace_compiler.target_binding`:

1. **`compiler_plan.json`** (`version = 2`):
   - `paired_gqa_tp8 = true` (`tp_attn = 8`, `tp_ffn = 8`, 2 workers per KV head, single attention weight scan across all 8 ACE cores).
   - `target.l2_bytes = 524288`, `target.l2_ways = 16`, `target.l2_streaming_policy` (`"streaming_bypass_brrip"` or `"lru"`), `target.streaming_bypass_region` (`"pim_weight_window"` or `"none"`), and `target.ddr_pim_arbitration = "doorbell_dynamic_qos"`.
   - Automatic cache-role `M=64` FFN kernel selection (`streaming_bypass_brrip -> full_k` `k_block=3584, 1 stripe, 1 aPack`; `lru -> half_k` `k_block=1792, 13 stripes, 26 aPacks`).
2. **`unified_compiler_receipt.json`**:
   - Records canonical `compiler_plan_sha256`, `default_unconstrained_qos_policy = "Fixed_QoS0"`, separated logical Decode command count (`63` per layer) vs physical batched ring ticket formula (`7 + 2 * B_dec * num_kv_heads = 23` per layer at `B_dec = 2, H_kv = 4`), and exact per-bucket `MatrixMov` accounting for both monolithic (`committed_matrix_mov_whole_1l`) and dynamic tail-split (`committed_matrix_mov_split_1l`, `extra_matrix_mov_per_split_layer`) FFN paths.
3. **`p94_manifest.json` & Linked Binaries (`ace-p94-gem5`, `ace-p94-sde`, `ace-p94-host`)**:
   - SHA-256 locked before any calibration or evaluation launch.
4. **Simulator Patch (`0019-arch-cpu-mem-p94-microarch-coopt.patch`) & Realized `gem5` Configuration**:
   - Verified before launch via `verify_p95_launch_args` and after execution against `summary.json`, `config.ini`, and `guest.bin` (`ACE_TP_JSON`) via `verify_p95_gem5_run`.

## 2. Key Files

- `0019-arch-cpu-mem-p94-microarch-coopt.patch`: Clean 9-file `gem5` patch adding dual ACE move ports (`--num-ace-move-units 2`), decoded uop cache (`--uop-cache-entries 512`), wide O3 LSU/MSHRs (`--o3-wide-lsu`), PIM-window physical-address streaming low-priority insertion (`--l2-hint-brrip`), and dynamic MMIO QoS doorbell register `0xF0` (`PIM_QOS_CTRL`).
- `qwen7b_p94_driver.c`: Unified 8-core ACE Prefill + 1-core dedicated Decode ring submission driver supporting `serial0`, `cross_qos0` (default unconstrained Dual-Rank PIM concurrency), `cross_qos1` (200 ns host turn + rank stagger), `cross_dyn` (physical ring-ticket closed-loop feedback), and Intel SDE non-zero numerical verification (`verify-sde-run` / `verify-host-check`).
- `run_p95_unified_eval.py`: End-to-end verification and locked-hardware `gem5 O3` harness (`verify-p0-p1a`, `prepare-calib`, `run-calib-case`, `finalize-calib`, `run-eval-case`, `collect-eval`, `check-frozen`).
- `results/`: Archived JSON receipts for P94 35-run O3 sweep, multi-core host benchmark, SDE forced-transfer verification, frozen P95 1P7D calibration, 12-run locked-hardware Makespan evaluation, and P95 closure audit.

## 3. Quick Verification Commands

```bash
# 1. Run Python + C + ace-opt unit test suite
PYTHONPATH=python ACE_OPT=build/ace-framework/tools/ace-opt/ace-opt \
  python3 -B -m unittest -v tests/framework/test_p94_coopt.py

# 2. Build dual-target (BRRIP + LRU) bundles and run 9-case Intel SDE forced-transfer check
python3 -B experiments/p94/run_p95_unified_eval.py verify-p0-p1a \
  --work-dir experiments/p94/work_p95_closure \
  --ace-opt build/ace-framework/tools/ace-opt/ace-opt \
  --sde64 "$ACE_SDE" --workers 8

# 3. Audit realized gem5 runs against their compiled bundle contract
python3 -B -m ace_compiler.target_binding \
  experiments/p94/work_p95/bundle_frozen \
  experiments/p94/work_p95/eval_runs/06_W3_4P28D_M64_Fixed_QoS0
```
