# ACE-Compiler

**Cross-request Prefill–Decode pipelining on x86 ACE and DDR5 DIMM-PIM.** The compiler maps BF16 Prefill to ACE and dispatches PIM work for a different, Decode-ready request. The LPDDR5X profiles are analytical scenarios.

## Paired GQA TP8 and shared DDR5

[Current compiler and evidence (中文)](experiments/p96/README.md) covers the standard model entry point, M64 cache-aware code generation, cross-request execution and reproduction of the measured guest. Use `--placement shared --fast-runtime --tensor-parallel 8` for the four-KV-head target. The simulator needs [patch 0019](experiments/p94/0019-arch-cpu-mem-p94-microarch-coopt.patch) after 0001–0018.

The unconstrained objective is joint completion time. The matched baseline already runs ACE Prefill and DIMM-PIM Decode concurrently. The results apply to the measured layer windows. The nonzero model checks and timing runs have different workloads.

## Overview

`ACE-Compiler` builds an end-to-end, functionally verified BF16 inference and simulation stack combining:

- **MLIR `ace` Dialect & LLVM `acev1` Codegen (`include/ace/`, `lib/`)**: Compiles HuggingFace Transformer configs into multi-tile BF16 ACE Prefill GEMM kernels (`TOP2BF16PS` + AVX10 vectorized packing + fused `TCVTROWPS2BF16L/H + VORPS` KV epilogues + instruction scheduling and software prefetching) alongside heterogeneous execution plans.
- **Unified Heterogeneous Runtime (`runtime/`, `tools/ace-run/`)**: Real BF16 model bundle execution (`config.json`, `weights.bin`, `plan.json`, `ace-host`, `ace-sde`, `ace-gem5`) with addressed DDR DIMM-PIM GEMV/Attention (`ace_addressed_pim.c`), dynamic request queue (`ace_queue.c`), cooperative Prefill/Decode scheduler (`ace_inference.c`, `ace_decode_progress.c`), and AVX10.2 Non-GEMM kernels (`ace_nn_ops_avx10.c`).
- **Cycle-accurate simulation and calibration** use gem5 v26.0 X86 O3, ACE v1.15 and addressed DDR5 DIMM-PIM (patches 0001–0018). The tests compare SDE and gem5 captures and check numerical error against NumPy. The PIM timing model still needs independent hardware validation.

## Earlier joint scheduling experiment (P92)

[P92 implementation and scope (中文)](experiments/p92/README.md) describes the opt-in dual Prefill bundle, the shared C scheduler and the matched two-policy comparison. Start with the [current checklist](docs/PROJECT_CHECKLIST.md) or the [reproduction steps](experiments/p92/REPRODUCE.md).

```bash
# CPU-only replay of recorded choices and checks of the reported measurements
bash scripts/check_p92.sh

# Inspect a compiled dual bundle on the frozen paired window
PYTHONPATH=python python3 -B -m ace_compiler joint-plan --bundle BUNDLE \
    --rows 13 --pos 64 --prefill-layers 4 --decode-layers 28 --kv-before 1024 1536
```

Use `--joint-prefill` at build time and explicit `--joint-policy joint` or `--joint-policy sequential` on `run` and `replay`. A positive `--decode-budget-us` filters **predicted Decode worker completion**. The [frozen zero-weight O3 window](experiments/p92/results/transfer.json) took 71.466 ms under joint selection and 70.207 ms under sequential selection. Joint selection was 1.79% slower. The [FFN timing analysis](experiments/p92/METHOD.md) explains the ranking error and its limits. End-to-end request latency remains outside that comparison.

## Documentation

- [ACE Prefill and DIMM-PIM Decode verification, including the three-request example (中文)](docs/VERIFIED_TENSOR.md)
- [P8 asymmetric calibration, paired controls and optimization handoff](experiments/placement/P8_HANDOFF.md)
- [Research plan, causal constraints, next measurements and submission targets](docs/RESEARCH_PLAN.md)
- [P7.1 phase-aware dispatch, raw timing audit and limits of 28-layer projection](experiments/placement/P71_VALIDATION.md)
- [P6.1 validation, 7B evidence and reproduction commands](experiments/placement/P61_VALIDATION.md)
- [Independent attention and FFN grid selection](experiments/placement/P61_DEPLOYMENT.md)
- [Numerical regression tests and PIM vocabulary timing](experiments/placement/P61_NUMERICS.md)
- [Service model, SLO attainment and tail latency](experiments/placement/P6_SERVICE.md)
- [P5 validation and scheduling results, including the 7B numerical check](experiments/placement/P5_VALIDATION.md)
- [Preserving concurrent dispatch during replica selection](experiments/placement/P5_REPLICA.md)
- [Trace tuning and held-out comparisons](experiments/placement/P5_TRACE_TUNING.md)
- [Joint deployment search, compilation and runtime dispatch](docs/JOINT_DEPLOYMENT.md)
- [Validation, measured capacity tradeoffs and open experiments](experiments/placement/P4_JOINT_VALIDATION.md)
- [Calibrated 28-layer service projections and assumptions](experiments/placement/P4_PROJECTION.md)
- [Tensor and GQA Prefill grids, numerical checks and performance handoff](docs/TENSOR_PREFILL.md)
- [Placement, cadence and row-order comparison driver](experiments/placement/TP_MATRIX.md)
- [Resumable Prefill and multiple Decode batches per chunk (P4)](docs/PREFILL_CADENCE.md)

- [Framework User & Developer Guide](docs/FRAMEWORK_GUIDE.md)
- [Inference Framework Architecture](docs/INFERENCE_FRAMEWORK.md)
- [Timed Replay & Trace Execution](docs/TIMED_REPLAY.md)
- [Hardware & Component Calibration Baselines](experiments/calibration/RESULTS.md)
- [gem5 ACE v1.15 & DDR DIMM-PIM Patches](third_party/gem5-patches/README.md)

## Repository Structure

```text
ACE-Compiler/
├── CMakeLists.txt                   # Out-of-tree C++20 MLIR/LLVM build configuration
├── docs/                            # Framework guides and design documentation
├── models/                          # HuggingFace BF16 model configs (Qwen2.5, Llama, Mixtral)
├── include/ace/                     # MLIR `ace` dialect, transforms, lowering, and C runtime ABI
├── lib/                             # C++20 MLIR passes and LLVM `acev1` lowering
├── runtime/                         # Unified C11 runtime (addressed PIM, inference, queue, AVX10 ops)
├── tools/                           # `ace-opt` compiler driver and `ace-run` bundle runtime binary
├── python/ace_compiler/             # Frontend, MLIR pipeline, weight packer, request runner, CLI
├── sim/                             # Shared gem5 X86 O3 simulation drivers (`se_ace_pim.py`, `se_ddr_o3.py`)
├── experiments/
│   ├── calibration/                 # Verified ACE, DDR4/5, oneDNN/LIBXSMM, PIM GEMV, and serving baselines
│   └── traces/                      # Real LLM serving request traces (Azure Code / Conv)
├── tests/                           # Unit and integration tests (`framework/`, `cross_request/`, `refresh/`, `schedule/`)
├── third_party/gem5-patches/        # `gem5 v26.0` ACE v1.15 + DDR DIMM-PIM patches (`0001–0018`)
└── scripts/                         # Build, environment, and end-to-end verification entrypoints
```

## Quick Verification

To inspect the TP4/FFN8 kernels for one 17-row Prefill chunk, use Python 3.11+ from the repository root. The planner uses no SDK, checkpoint or simulator.

```bash
PYTHONPATH=python python3 -B -m ace_compiler tensor-plan --config models/qwen2.5-7b.json \
  --tensor-parallel 4 --ffn-tensor-parallel 8 --prefill-threads 8 --valid-rows 17
bash scripts/check_tensor.sh          # Static checks only
bash scripts/check_tensor.sh --sde    # Experimental host, nonzero cross-request example
```

For a saved run, `verify-tensor --bundle BUNDLE --result RESULT_JSON` checks the retained optimized IR, linked functions, dispatch and available ROI counters. See the [workflow and scope](docs/VERIFIED_TENSOR.md) before interpreting the output.

```bash
# Offline unit tests in a clean Linux checkout (C/C++, Python, NumPy, no gem5)
# For historical P5/P6 identities, use a Git checkout containing commit 1ed41e5.
# On 13950hx or hepout, use this entry point to load local NumPy and disable SDE/gem5.
bash scripts/check_framework.sh --offline
# Or run unittest directly in an environment with NumPy.
python3 -B -m unittest discover -s tests/framework -p 'test_*.py' -v
python3 -B -m unittest discover -s tests/refresh -p 'test_*.py' -v
python3 -B experiments/calibration/test_calibration.py -v

# Full build & verification on experimental host (13950hx)
bash scripts/check_p8.sh                 # offline evidence, negative controls and scheduler tests
bash scripts/check_p8.sh --sde           # 28-layer queue and driver validation
bash scripts/check_p8.sh --o3            # adds a fresh five-arm H128 smoke campaign
bash scripts/demo_p71.sh                 # two synthetic prompts in SDE
bash scripts/check_p6.sh  # historical portable checks, P6.1 ELF identity requires its own checkout
bash scripts/check_framework.sh          # toolchain and SDE
bash scripts/check_framework.sh --gem5   # also enables ACE_TEST_GEM5 for P0, P2 and P3
bash scripts/check_calibration.sh
```
