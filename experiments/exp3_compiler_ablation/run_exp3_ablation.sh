#!/usr/bin/env bash
# Exp 3: True Compiler-Driven 2x2 Mechanism Ablation (C0 / C1 / C2 / C3)
# Compiles the EXACT SAME MLIR source (`exp3_ablation_kernels.mlir`) under 4 real
# `ace-opt` pass configurations across 6 DDR5/DDR4 serving regimes, verifies all
# 24 compiled binaries on Intel SDE (-future-ag), and executes all 24 closed-loop
# gem5 O3 + native AcePimDoorbell simulations using the compiler's own schedule plan.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp3_compiler_ablation"
EXP2_SIM="${REPO_ROOT}/experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"
BUILD_DIR="${REPO_ROOT}/build/exp3_ablation"
OUT_DIR="${EXP_DIR}/results"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"
ACE_OPT="${REPO_ROOT}/build/ace-compiler/tools/ace-opt/ace-opt"
GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

# 6 Representative Serving Regimes (tag:dram:ddr_ch:b_dec:s_dec:layers)
REGIMES=(
  "r1_single_16k:ddr5_4ch:4:0:16384:2"
  "r2_fallback_b1_1k:ddr5_4ch:4:1:1024:2"
  "r3_mid_b2_4k:ddr5_4ch:4:2:4096:2"
  "r4_bal_b4_16k:ddr5_4ch:4:4:16384:2"
  "r5_heavy_b8_16k:ddr5_4ch:4:8:16384:2"
  "r6_ddr4_b2_16k:ddr4_2ch:2:2:16384:2"
)

# 2x2 Ablation Matrix (cfg:channel_isolation:adaptive_split:epoch_staged_kv:fuse_kv_epilogue)
CONFIGS=(
  "C0:false:false:false:false"
  "C1:false:false:false:true"
  "C2:true:true:false:false"
  "C3:true:true:true:true"
)

echo "=== [1/4] Compiling All 24 (6 Regimes x 4 Configs) via Real MLIR ace-opt + LLVM 24 (6-way parallel) ==="
build_one() {
  local rtag="$1" dram="$2" ch="$3" bdec="$4" sdec="$5" layers="$6"
  local cfg="$7" iso="$8" adap="$9" stg="${10}" fus="${11}"
  local tag="${rtag}_${cfg}"
  local cdir="${BUILD_DIR}/${tag}"
  mkdir -p "$cdir"

  if [ -f "${cdir}/gem5_elf" ] && [ -f "${cdir}/plan.json" ] && [ "${EXP3_CLEAN_BUILD:-0}" -eq 0 ]; then
    return 0
  fi

  "$ACE_OPT" "${EXP_DIR}/exp3_ablation_kernels.mlir" \
    --ace-ddr-pim-partition="ddr-channels=${ch} decode-batch=${bdec} decode-seq-len=${sdec} num-layers=${layers} layer-prefill-n=1536 channel-isolation=${iso} adaptive-channel-split=${adap} epoch-staged-kv=${stg}" \
    --ace-prefill-tile-blocking="k-block=512 on-demand-pack=true tile-transpose-pack=true anti-alias-pad=true snake-order=true" \
    --ace-kv-layout-fusion="num-channels=${ch} num-banks=16 use-tcvtrow=true fuse-kv-epilogue=${fus} fuse-linear-epilogue=true" \
    --ace-schedule-prefetch="sw-pipeline=true interleave=true k-unroll=2 prefetch-dist=8" \
    --ace-emit-access-profile="ddr-channels=${ch} l2-bytes=524288 emit-schedule-plan=true" \
    -o "${cdir}/opt.mlir"

  "$ACE_OPT" "${cdir}/opt.mlir" --convert-ace-to-llvm -o "${cdir}/llvm.mlir"
  "$ACE_MLIR_TRANSLATE" --mlir-to-llvmir "${cdir}/llvm.mlir" -o "${cdir}/kernels.ll"
  "$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
    -verify-machineinstrs -filetype=asm "${cdir}/kernels.ll" -o "${cdir}/kernels.s"
  "$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
    -verify-machineinstrs -filetype=obj "${cdir}/kernels.ll" -o "${cdir}/kernels.o"

  local TOP_CNT COL_CNT TCVT_CNT PF_CNT SPILLS
  TOP_CNT=$(grep -ic "top2bf16ps" "${cdir}/kernels.s" || true)
  COL_CNT=$(grep -ic "tilemovcol" "${cdir}/kernels.s" || true)
  TCVT_CNT=$(grep -ic "tcvtrowps2bf16" "${cdir}/kernels.s" || true)
  PF_CNT=$(grep -ic "prefetcht0" "${cdir}/kernels.s" || true)
  SPILLS=$(grep -icE "tilestored|tileloadd" "${cdir}/kernels.s" || true)
  test "$SPILLS" -eq 0

  python3 - "${cdir}/opt.mlir" "${cdir}/compiled_plan.h" "${cdir}/plan.json" \
    "$rtag" "$cfg" "$dram" "$ch" "$bdec" "$sdec" "$layers" \
    "$TOP_CNT" "$COL_CNT" "$TCVT_CNT" "$PF_CNT" "$SPILLS" << 'PYEOF'
import json, re, sys
opt_mlir, out_h, out_json = sys.argv[1:4]
rtag, cfg, dram = sys.argv[4:7]
ch, bdec, sdec, layers = map(int, sys.argv[7:11])
top_cnt, col_cnt, tcvt_cnt, pf_cnt, spills = map(int, sys.argv[11:16])

text = open(opt_mlir, encoding="utf-8").read()
target_fn = "@ace_prefill_kv_m32" if bdec == 0 else "@ace_prefill_kv_m64"
m_fn = re.search(rf"func\.func\s+{re.escape(target_fn)}\b.*?^\s*\}}", text, re.S | re.M)
assert m_fn, f"Function {target_fn} not found in {opt_mlir}"
body = m_fn.group(0)
m_plan = re.search(r'"ace\.schedule_plan"\(\)\s*<\{([^}]+)\}>', body)
assert m_plan, f"ace.schedule_plan not found in {target_fn}"
attrs = m_plan.group(1)

def get_int(key):
    m = re.search(rf"{key}\s*=\s*(-?\d+)", attrs)
    assert m, f"Missing int attr {key} in {attrs}"
    return int(m.group(1))

def get_bool(key):
    m = re.search(rf"{key}\s*=\s*(true|false)", attrs)
    assert m, f"Missing bool attr {key} in {attrs}"
    return 1 if m.group(1) == "true" else 0

plan = {
    "regime": rtag,
    "config": cfg,
    "dram": dram,
    "ddr_channels": ch,
    "b_dec": bdec,
    "s_dec": sdec,
    "layers": layers,
    "pipeline_mode": get_int("pipeline_mode"),
    "prefill_ch_mask": get_int("prefill_channel_mask"),
    "pim_ch_mask": get_int("pim_channel_mask"),
    "epoch_staged_kv": get_bool("epoch_staged_kv"),
    "kv_fused": get_bool("kv_epilogue_fused"),
    "est_ace_ns": get_int("est_ace_ns"),
    "est_pim_ns": get_int("est_pim_ns"),
    "est_makespan_ns": get_int("est_makespan_ns"),
    "asm_top2bf16ps": top_cnt,
    "asm_tilemovcol": col_cnt,
    "asm_tcvtrow": tcvt_cnt,
    "asm_prefetcht0": pf_cnt,
    "asm_tile_spills": spills,
}
plan["is_isolated"] = int((plan["prefill_ch_mask"] & plan["pim_ch_mask"]) == 0)
plan["prefill_channels"] = bin(plan["prefill_ch_mask"]).count("1") if plan["is_isolated"] else 0

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(plan, f, indent=2)

hdr = f"""#ifndef EXP3_COMPILED_PLAN_H
#define EXP3_COMPILED_PLAN_H
#define COMPILED_PIPELINE_MODE   {plan['pipeline_mode']}
#define COMPILED_PREFILL_CH_MASK {plan['prefill_ch_mask']}
#define COMPILED_PIM_CH_MASK     {plan['pim_ch_mask']}
#define COMPILED_EPOCH_STAGED_KV {plan['epoch_staged_kv']}
#define COMPILED_KV_FUSED        {plan['kv_fused']}
#define COMPILED_EST_ACE_NS      {plan['est_ace_ns']}LL
#define COMPILED_EST_PIM_NS      {plan['est_pim_ns']}LL
#define COMPILED_EST_MAKESPAN_NS {plan['est_makespan_ns']}LL
#endif
"""
with open(out_h, "w", encoding="utf-8") as f:
    f.write(hdr)

print(
    f"  [{rtag:17s} {cfg}] mode={plan['pipeline_mode']} "
    f"pre=0x{plan['prefill_ch_mask']:x} pim=0x{plan['pim_ch_mask']:x} "
    f"staged={plan['epoch_staged_kv']} kv_fus={plan['kv_fused']} "
    f"tcvt={tcvt_cnt:2d} spills={spills} est_ms={plan['est_makespan_ns']/1000.0:.1f}us"
)
PYEOF

  gcc -O2 -std=c11 -I"${REPO_ROOT}/include" -I"${cdir}" \
    "${EXP_DIR}/exp3_ablation_driver.c" "${cdir}/kernels.o" -lm \
    -o "${cdir}/sde_elf"
  gcc -O2 -static -std=c11 -DACE_GEM5_DOORBELL -I"${REPO_ROOT}/include" -I"${cdir}" \
    "${EXP_DIR}/exp3_ablation_driver.c" "${cdir}/kernels.o" -lm \
    -o "${cdir}/gem5_elf"
}

BPIDS=()
for rspec in "${REGIMES[@]}"; do
  IFS=':' read -r rtag dram ch bdec sdec layers <<< "$rspec"
  for cspec in "${CONFIGS[@]}"; do
    IFS=':' read -r cfg iso adap stg fus <<< "$cspec"
    build_one "$rtag" "$dram" "$ch" "$bdec" "$sdec" "$layers" "$cfg" "$iso" "$adap" "$stg" "$fus" &
    BPIDS+=($!)
    while [ "$(jobs -rp | wc -l)" -ge 6 ]; do
      sleep 0.2
    done
  done
done
BFAIL=0
for pid in "${BPIDS[@]}"; do
  if ! wait "$pid"; then BFAIL=1; fi
done
test "$BFAIL" -eq 0

echo "=== [2/4] Gate 1: Intel SDE (-future-ag) Functional & Plan-Consistency Verification (All 24 Binaries) ==="
for rspec in "${REGIMES[@]}"; do
  IFS=':' read -r rtag dram ch bdec sdec layers <<< "$rspec"
  for cspec in "${CONFIGS[@]}"; do
    IFS=':' read -r cfg iso adap stg fus <<< "$cspec"
    tag="${rtag}_${cfg}"
    cdir="${BUILD_DIR}/${tag}"
    out=$("$ACE_SDE" -future-ag -- "${cdir}/sde_elf" "$bdec" 1024 0 1)
    echo "$out" | grep -q '"plan_verified":1' || { echo "FAIL SDE plan_verified on $tag: $out"; exit 1; }
    if [ "$fus" = "false" ]; then
      echo "$out" | grep -qE '"host_repacks":[1-9]' || { echo "FAIL expected host_repacks>0 on unfused $tag: $out"; exit 1; }
    else
      echo "$out" | grep -q '"host_repacks":0' || { echo "FAIL expected host_repacks==0 on fused $tag: $out"; exit 1; }
    fi
  done
done
echo "  ALL 24/24 Intel SDE (-future-ag) compiler-plan & KV-repack/fusion checks PASSED!"

if [ "${1:-}" = "--sde-only" ]; then
  exit 0
fi

echo "=== [3/4] Gate 2: Running All 24 Compiler-Driven gem5 O3 Closed-Loop Simulations ==="
if [ "${1:-}" = "--clean" ]; then
  rm -rf "${OUT_DIR}/gem5_runs"
fi
mkdir -p "${OUT_DIR}/gem5_runs"

run_case() {
  local tag="$1" dram="$2" place="$3" pre_ch="$4" bdec="$5" sdec="$6" use_va="$7" layers="$8"
  local cdir="${BUILD_DIR}/${tag}"
  local d="${OUT_DIR}/gem5_runs/${tag}"
  if [ -f "${d}/summary.json" ]; then
    cp -f "${cdir}/plan.json" "${d}/plan.json"
    return 0
  fi
  mkdir -p "$d"
  cp -f "${cdir}/plan.json" "${d}/plan.json"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "$EXP2_SIM" \
    --dram "$dram" --placement "$place" --prefill-channels "$pre_ch" \
    "${cdir}/gem5_elf" "$bdec" "$sdec" "$use_va" "$layers" >"${d}/run.log" 2>&1
}

PIDS=()
launch() {
  "$@" &
  PIDS+=($!)
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do
    sleep 0.5
  done
}

for rspec in "${REGIMES[@]}"; do
  IFS=':' read -r rtag dram ch bdec sdec layers <<< "$rspec"
  for cspec in "${CONFIGS[@]}"; do
    IFS=':' read -r cfg iso adap stg fus <<< "$cspec"
    tag="${rtag}_${cfg}"
    cdir="${BUILD_DIR}/${tag}"
    # Derive gem5 physical memory placement AUTOMATICALLY from compiler's plan.json!
    read -r is_iso pre_ch <<< "$(python3 -c "import json; d=json.load(open('${cdir}/plan.json')); print(d['is_isolated'], d['prefill_channels'])")"
    if [ "$is_iso" -eq 1 ]; then
      place="isolated_ch"
      use_va=1
    else
      place="shared_ddr"
      use_va=0
    fi
    launch run_case "$tag" "$dram" "$place" "$pre_ch" "$bdec" "$sdec" "$use_va" "$layers"
  done
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more Exp 3 gem5 runs failed!"
  exit 1
fi

echo "=== [4/4] Generating Exp 3 2x2 Ablation, Model Residual & Tail Latency Report ==="
python3 "${EXP_DIR}/parse_exp3_results.py" "${OUT_DIR}/gem5_runs" "${OUT_DIR}/EXP3_ABLATION_REPORT.md"
cat "${OUT_DIR}/EXP3_ABLATION_REPORT.md"
