# Unified ACE Compiler Status

This document records the executable mainline on `research/p90-verified-plans`.

## Executable flow

1. `CompileTarget` validates the addressed ACEv1 + DDR-PIM contract against the model shape.
2. `unified_plan.py` derives one deterministic plan for Panel32 blocking, Prefill fusion, K-loop software pipelining, prefetch and Decode PIM publication.
3. `pipeline.py` passes that plan to `ace-prefill-tile-blocking`, `ace-kv-layout-fusion` and `ace-schedule-prefetch`.
4. The optimized MLIR is parsed back into `compiler_lowering`, so the bundle records the lowering that actually happened.
5. Tensor M16/M32/M64 variants reuse the same plan and bind their stage profile to its SHA-256.
6. Runtime callbacks record the selected pipeline mode, PIM partition descriptor and fallback reason in `ace_result_t` and JSON reports.

## Contract boundaries

The executable mainline currently supports one addressed Decode vector stream with DDR5, four channels, fixed 2+2 channel split, epoch-staged KV and 512 KiB calibrated L2. Unsupported combinations fail before lowering. The NPU/LPDDR extension has an IR shape and explicit fail-fast runtime symbols, but it is not claimed as an executable backend.

## Remaining implementation work

- Complete nonzero Qwen2.5-7B correctness closure for all seven projections and KV publication.
- Add explicit fusion and software-pipeline semantic checks for the ablation pairs.
- If the paper claims dynamic profile selection in service execution, connect the generated profile to the default service admission path.
- Parameterized channel/bank layouts, arbitrary L2 and CPU/NPU+PIM require new lowering and runtime ABI work.

The project checklist is the source of truth for stage acceptance and evidence scope.
