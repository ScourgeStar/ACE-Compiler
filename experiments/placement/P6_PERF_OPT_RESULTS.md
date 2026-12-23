# P6 performance results and revised evidence

The [P6.1 validation report](P61_VALIDATION.md) identifies the current measurements, regressions and reproduction commands. The [original P6 report at 21299a0](https://github.com/ScourgeStar/ACE-Compiler/blob/21299a0737f9bb37077b9bc22f3c8a0ca1bc1ae1/experiments/placement/P6_PERF_OPT_RESULTS.md) remains available for the history of Hybrid-8P, controller scheduling, layer placement and dynamic slicing.

## Corrections to the original interpretation

- The large two-layer runs use real Qwen dimensions and zero projection weights for timing. The numerical checks run separately. Full 28-layer trace results are [analytical projections](P6_SERVICE.md). No result here establishes measured end-to-end 7B service throughput.
- The old AVX Softmax had a BF16 rounding counterexample at 2,048 entries. The old CPU vocabulary timing omitted a global reduction across workers. Repeated `db4` timing iterations also reused the same request state. [P6.1 numerical and driver checks](P61_NUMERICS.md) describe the repairs and the scope of the new measurements.
- Treat direct comparisons across P5 and P6 as historical observations. Compiler, simulator and grid changes can all affect time. [Matched grid comparisons](P61_DEPLOYMENT.md) bind the topology, weights, simulator and execution options. A zero-replica policy and a Hybrid grid remain candidates. The winning choice depends on the workload.
- Dual row buffers represent an optimistic sensitivity with no calibrated area, power or timing costs. Prefill overlap ticks are a time intersection. A matched serial run is required to quantify latency saved.
- The P5 deployment replay requires its own frozen guest and simulator. P6.1 tests this replay in an isolated source tree, rejects a P5-trained deployment on a different ELF and calibrates the current P6 guest separately.
