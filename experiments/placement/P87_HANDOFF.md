# P8.7 / `paper-v1.0-freeze` — Reusable Shared-Panel ACE Prefill Synthesis

`--tensor-auto-plan` (`tensor_auto_plan=True`, forwarded identically through both
`python3 -m ace_compiler build --tensor-auto-plan` and `ace_compiler.framework.build`)
synthesizes per-projection `(a_pack_cols, k_block, n_block)` from hardware cache
parameters `(C_L2, A_L2, L_line, W_p)` and tensor shard shapes `(m, n, k)` over
single-copy shared `panel32` weights (`python/ace_compiler/auto_plan.py` +
`lib/Transforms/ACEHeteroPasses.cpp`):

1. **Parity-Preserving Compact Scratchpad Stride (`odd_apack_cols`)**:
   Selects `c_A*(mb) = 2 * (mb // 2) + 1` in `{1, 3, 5}` for `mb in {1, 2, 4}` so
   `gcd(c_A*, 2^s) == 1` across all power-of-two L1D/L2 cache sets without inflating
   `mb == 1` (`m == 16`) from 1 to 2 cache lines. Legacy builds without
   `ace.anti_alias_pad` preserve 100% identical IR and `.text` hashes.
2. **L2-Headroom `K_b` Segmentation (`base_segmented_k_block`)**:
   Uses dominant per-K operand sweep `dom_rate = max(32 * c_A*, 2 * W_p)` plus one
   streamed `panel32` (`2 * W_p = 64 B/K`): single-pass `K` when `(dom_rate + 64) * K`
   fits within `5 / 8` of private L2 (`320 KiB` at `512 KiB` L2), else segments
   `dom_rate * K_b` within `3 / 8` of L2 minus a 64-line prefetch guardband (`188 KiB`),
   enforcing exact divisibility `K % K_b == 0` on fused KV epilogues (`V` projection:
   `896` at `m=64`, `1792` at `m=32` and `m=16`).
3. **Closed-Form Repack-vs-Partial-Sum Phase Selection (`choose_n_block`)**:
   Evaluates `eta = Delta_repack / Delta_partial_c`, enabling outer `N=256` striping
   iff `S_k > 1`, `n > 256`, `not is_kv_proj`, and `eta < 1`.

## Provenance & Frozen Stage-2 Object Hashes (`Qwen2.5-7B`, `shared TP4/FFN8`)

- **Frozen Official Codegen (`stage2_auto` / `paper-v1.0-freeze`)**:
  - `tensor_m16.opt.mlir`: `a3055b89bd8163e60dde127bd528504ff57a2fd681e235b6ba055067ce81b3f9`
  - `tensor_m16.o (.text)`: `88c53916107aaba289e00125773db0c9a23d7fb2b586d68f88e0a687d1f8f09c` (`k_block = [3008, 3008, 1792, 896, 3008, 3008, 2368]`)
  - `tensor_m32.opt.mlir`: `d7e9dfd54a98e8e9a58cb63e4b29eac40d14706f92ed11b27909ccaf1cd9ab77`
  - `tensor_m32.o (.text)`: `9a9320e2074f0c2c9915c77c17bc69272d2ba25d2cda56cb6df772f05bc0e4db` (`k_block = [1792, 1792, 1792, 896, 1792, 1792, 1984]`)
  - `tensor_m64.opt.mlir`: `3e2d20a0a98213984e0cb61eeb7bf559bbed5d2c9fe4d572203928db6ce8e1fb`
  - `tensor_m64.o (.text)`: `c76df632f632daf0a3b97106f655af90e80644e8025ba6cbba12e444a5642006` (`k_block = [896, 896, 896, 896, 896, 896, 1184]`)
- **Stage-1 Note (`build/p87/stage1`, `pos=0` isolated 1-layer causal ablation)**:
  - Recorded on pre-`fix_vproj` `n0_odd` where local `m=16` `V` ran `k_block=3584` (`1` split) instead of `1792` (`2` splits). Retained strictly as a version-labeled 1-layer `pos=0` mechanism ablation (`15.375 -> 12.788 -> 9.895 ms`), never used as a `pos=448` serial baseline for Stage-2 `1P7D`.
