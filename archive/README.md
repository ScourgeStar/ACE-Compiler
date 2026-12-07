# Archived Legacy Research (`legacy-moe-sparse-prefetch`)

This directory archives artifacts from earlier research directions (Nov–Dec 4, 2026) that have been superseded by the current **x86 ACE Prefill + DDR DIMM-PIM Decode Heterogeneous Compiler & Pipelining** roadmap:

- `docs/FRAMEWORK_SPEC.md`: Earlier ACE-only structured block-sparse (`ACE-BSR`), Swing Modulo Scheduling (`ACE-SMS`), and `AceSGPrefetcher` specification.
- `include/ace/Runtime/{ace_bsr.h,ace_moe_bucket.h,ace_sg_prefetch_abi.h}`: Legacy sparse BSR, MoE bucket, and scatter-gather prefetcher headers.
- `lib/Transforms/ACESwingModuloPipelining.cpp`: Legacy sparse sub-block SMS pass stub.
- `python/ace_compiler/bsr_packer.py`: Legacy 64B ACE-BSR sparse weight packer.
- `third_party/gem5-patches/sg_prefetcher_skeleton/ace_sg_prefetcher.hh`: Legacy hardware scatter-gather prefetcher skeleton.
- `tests/smoke/{ace_sms_bf16_smoke.ll,smoke_driver.c}` and `scripts/run_smoke_sde_gem5.sh`: Legacy sparse BSR BF16 smoke kernel (its toolchain verification record remains archived in `docs/baselines/2026-12-06-bf16-smoke/`).

All reusable infrastructure (`gem5 v26.0` `ace-v1-o3` ISA/O3 patches, MLIR `ace` dialect, LLVM 24 `acev1` lowering, and Intel SDE + gem5 O3 verification harness) remains active in the repository root.
