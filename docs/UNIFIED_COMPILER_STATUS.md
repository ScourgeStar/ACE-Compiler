# Unified ACE Compiler Status

The current [paired GQA path](../experiments/p96/README.md) is built through `ace_compiler build --placement shared --fast-runtime --tensor-parallel 8`. It uses four pairs of Prefill workers and a dedicated Decode worker on shared DDR5. Single-stream and previously compiled deployments retain their existing defaults.

## Paired GQA target

The public builder and the measurement driver use `compile_coopt_buckets` and `coopt_kernel_header`. A generic bundle stores the projected kernels and measured-work formulas in `plan.json` under `paired_gqa_lowering`. On load, the compiler recreates the plan and checks the input IR, optimized access profiles, SwiGLU strides and linked ELF functions. The ordinary and window drivers have different top-level entry points. [The build check](../experiments/p96/verify_pipeline.py) reproduces both sets of kernel objects and the exact timed guest.

`cross` uses immediate, dual-rank execution by default. An FFN-start snapshot selects the whole or split kernel. Physical callback counts account for the worker that actually ran each tail. Experiments with layer-level rank switching use the window driver. The standard model service does not enable that controller.

The records below describe the earlier P90 path.

## Executable flow

1. `CompileTarget` validates the addressed ACEv1 + DDR-PIM contract against the model shape.
2. `unified_plan.py` derives one deterministic plan for Panel32 blocking, Prefill fusion, K-loop software pipelining, prefetch and Decode PIM publication.
3. `pipeline.py` passes that plan to `ace-prefill-tile-blocking`, `ace-kv-layout-fusion` and `ace-schedule-prefetch`.
4. The optimized MLIR is parsed back into `compiler_lowering`, so the bundle records the lowering that actually happened.
5. Tensor M16/M32/M64 variants reuse the same plan and bind their stage profile to its SHA-256.
6. Runtime callbacks record the selected pipeline mode, PIM partition descriptor and fallback reason in `ace_result_t` and JSON reports.

## Contract boundaries

The executable mainline currently supports one addressed Decode vector stream with DDR5, four channels, fixed 2+2 channel split, epoch-staged KV and 512 KiB calibrated L2. Unsupported combinations fail before lowering. The NPU/LPDDR extension has an IR shape and explicit fail-fast runtime symbols, but it is not claimed as an executable backend.

## Earlier P90 scope and subsequent work

- P96 validates nonzero single-layer projections at 7B dimensions and tests a small multilayer model. A full 7B checkpoint generation rate is outside the window claim.
- P96 checks parity accumulation, fused FFN blocking, memory profiles and the selected kernels in both linked binaries. Separate speedups for individual front-end features remain outside the claim.
- If the paper claims dynamic profile selection in service execution, connect the generated profile to the default service admission path.
- Parameterized channel/bank layouts, arbitrary L2 and CPU/NPU+PIM require new lowering and runtime ABI work.

The project checklist is the source of truth for stage acceptance and evidence scope.
