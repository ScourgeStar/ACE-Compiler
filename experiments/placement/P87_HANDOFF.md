# P8.7 — First-Principles Per-Projection Auto-Plan & Odd Cache-Set Stride

`--tensor-auto-plan` (`tensor_auto_plan=True`) replaces manual `--tensor-n-block`
and `--tensor-prefer-single-k` flags with three parameter-free compiler rules
over shared `panel32` weights (`python/ace_compiler/auto_plan.py` +
`lib/Transforms/ACEHeteroPasses.cpp`):

1. **Odd Cache-Line Stride (`odd_apack_cols`)**:
   Guarantees `gcd(aPackCols, 2^s) == 1` across all L1D/L2 cache sets (`aPackCols`
   in `{1, 3, 5}` for `mb` in `{1, 2, 4}`). Fixes `mb == 1` (`m == 16`), where
   `isPowerOfTwo(1)` previously padded `1 -> 2` (128 B even stride, skipping
   all odd cache sets and doubling `aPack` span from 112 KiB to 224 KiB).
   Legacy builds without `ace.anti_alias_pad` op attributes keep 100% identical
   IR, object, and `stage_profile.h` SHA-256 hashes.
2. **L2-Headroom `K_b` Segmentation (`base_segmented_k_block`)**:
   Preserves divisor-aligned L2 `K_b` for fused KV epilogues (`896` on `M64`,
   `1792` on `M32/M16`) and multi-core L2 headroom (`3008+576` on `m=16`,
   `1792` on `m=32`, `1152` on `m=64`).
3. **Analytical Repack-vs-Partial-Sum `N_b` Elimination (`choose_n_block`)**:
   Compares extra activation repack bytes `(R - 1) * (2*m*k + 32*a_cols*k)`
   against saved FP32 partial-sum round-trips `(S_k - 1) * 8*m*n`, automatically
   disabling outer `N=256` strips (`n_block = 0`) whenever repack dominates.

## Measured Results on `hep` (9-Core `gem5 O3` + 4-Channel Shared DDR5 PIM)

- **7B `M16` Isolated 1-Layer Prefill (`7,282,688` MatrixOPs)**:
  - `C_base` (`N256`, even `aPack`): `15.375 ms`, `694.34 MiB` DRAM, `10.80M` L2 misses
  - `B_n0` (`N0`, even `aPack`): `12.788 ms`, `625.70 MiB` DRAM, `10.04M` L2 misses
  - `Auto` (`n0_odd`): **`9.895 ms`** (`-22.62%` vs `B_n0`, `-35.64%` vs `C_base`),
    **`498.86 MiB`** DRAM (`-126.84 MiB` vs `B_n0`), **`8.00M`** L2 misses, barrier
    `3.449 -> 0.911 ms` (`-73.6%`).
  - Under odd `aPack`, `qkv_single_odd` (`10.097 ms`, `510.28 MiB`) and
    `all_single_odd` (`10.379 ms`, `525.94 MiB`) both improve dramatically over
    P8.6 `single` (`13.220 ms`, `655.55 MiB`), while `n0_odd` (`9.895 ms`) wins
    overall due to lower 8-core barrier skew (`0.911` vs `1.215` / `1.672 ms`).
- **7B Dense Non-Zero `M16` Gate Shard (`16 x 3584 x 2368`, 1-Core O3 + SDE)**:
  - Exact 37,888 FP32 elements matched; `all_single_odd` reaches `2,396,391`
    cycles (`-7.16%` vs P8.6 `single` `2,581,133`, `-41.09%` vs `base` `4,067,933`);
    `n0_odd` reaches `2,420,558` cycles (`-6.22%` vs P8.6 `single`).
- **7B Cross-Request Concurrent `1P7D` (`pos=448, KV=[1280,1280], aware`)**:
  - `M16 1P7D`: `21.896 ms` (`C_base`) -> `20.103 ms` (`B_n0`) -> **`18.010 ms`** (`Auto`,
    `-10.41%` vs `B_n0`, `-17.74%` vs `C_base`; DRAM `573.50 -> 481.04 MiB`).
  - `M32 1P7D`: `21.869 ms` (`C_base`) -> `19.482 ms` (`B_n0`) -> **`19.318 ms`** (`Auto`,
    `-11.67%` vs `C_base`, Decode `16.598 -> 16.323 ms`, gate wait `2.513 -> 2.183 ms`).
  - `M64`: `.opt.mlir` and `.text` machine code are 100% identical to `B_n0`
    (`4P28D` concurrent window `103.854 -> 91.944 ms`, `-11.47%`).
