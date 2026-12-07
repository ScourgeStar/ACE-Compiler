#!/usr/bin/env bash
# Exp 1A: Cycle-Accurate CPU ACE Prefill/Decode Calibration on Multi-Channel DDR4 & DDR5
#   - Gate 1: Intel SDE (-future-ag) bit-exact check across 1x8, 2x4, 4x2 kernels & KV layouts
#   - Gate 2: gem5 O3 ROI timing sweep across Qwen2.5-7B shapes (kv_proj 512x3584, q_proj 3584x3584)
#             comparing ACE-Compiler multi-tile kernels vs LIBXSMM 2.0 ACE1 baseline
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp1_calibration"
BUILD_DIR="${REPO_ROOT}/build/exp1a"
OUT_DIR="${EXP_DIR}/results/exp1a"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"

GEM5_BIN=""
for cand in "${ACE_GEM5_ROOT}/build/X86/gem5.fast" \
            "${ACE_GEM5_PREBUILT}/gem5.fast"; do
  if [ -x "$cand" ]; then
    GEM5_BIN="$cand"
    break
  fi
done
if [ -z "$GEM5_BIN" ]; then
  echo "ERROR: gem5.fast not found" >&2
  exit 1
fi

# Pin heavy simulation processes to E-cores (16-31) on 13950HX ES for rock-solid determinism
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

echo "=== [1/4] Compiling LLVM 24 ACEv1 multi-tile kernels & LIBXSMM baseline ==="
"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=asm \
  "${EXP_DIR}/ace_qwen_kernels.ll" -o "${BUILD_DIR}/ace_qwen_kernels.s"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj \
  "${EXP_DIR}/ace_qwen_kernels.ll" -o "${BUILD_DIR}/ace_qwen_kernels.o"

TOP_CNT=$(grep -ic "top2bf16ps" "${BUILD_DIR}/ace_qwen_kernels.s")
echo "Total top2bf16ps emitted across 1x8/2x4/4x2 kernels: ${TOP_CNT}"
test "$TOP_CNT" -ge 24

# SDE verification binary (no gem5 magic opcodes)
gcc -O2 -std=c11 -I"${REPO_ROOT}/include" \
  "${EXP_DIR}/exp1_ace_qwen_bench.c" "${BUILD_DIR}/ace_qwen_kernels.o" -lm \
  -o "${BUILD_DIR}/exp1_sde_elf"

# Static gem5 ROI binary (with m5_work_begin / m5_work_end)
gcc -O2 -static -std=c11 -DACE_GEM5_ROI -I"${REPO_ROOT}/include" \
  "${EXP_DIR}/exp1_ace_qwen_bench.c" "${BUILD_DIR}/ace_qwen_kernels.o" -lm \
  -o "${BUILD_DIR}/exp1_gem5_roi_elf"

# Optional LIBXSMM 2.0 ACE baseline (static if lib exists)
HAS_LIBXSMM=0
if [ -f "${ACE_LIBXSMM_ROOT}/lib/libxsmm.a" ]; then
  if gcc -O2 -static -std=c11 -DACE_GEM5_ROI \
       -I"${ACE_LIBXSMM_ROOT}/include" \
       "${EXP_DIR}/exp1_libxsmm_bench.c" \
       "${ACE_LIBXSMM_ROOT}/lib/libxsmm.a" -lm -lpthread -ldl \
       -o "${BUILD_DIR}/exp1_libxsmm_gem5_elf" 2>"${BUILD_DIR}/libxsmm_build.log"; then
    HAS_LIBXSMM=1
    echo "Built LIBXSMM 2.0 ACE baseline: ${BUILD_DIR}/exp1_libxsmm_gem5_elf"
  else
    echo "Note: static LIBXSMM link skipped (see ${BUILD_DIR}/libxsmm_build.log)"
  fi
fi

echo "=== [2/4] Gate 1: Intel SDE (-future-ag) Functional Verification ==="
for cfg in "kv_1x8 1 512 256 1 0" "kv_1x8_m16 16 512 256 1 1" "kv_2x4 32 512 256 1 2" "kv_4x2 64 512 256 1 2"; do
  # shellcheck disable=SC2086
  "$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp1_sde_elf" $cfg
done

echo "=== [3/4] Gate 2: gem5 O3 ROI Sweep (Qwen2.5-7B real shapes) ==="
rm -rf "${OUT_DIR:?}"/*

run_case() {
  local tag="$1"
  local dram="$2"
  local bin="$3"
  shift 3
  local case_dir="${OUT_DIR}/${tag}"
  mkdir -p "$case_dir"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$case_dir" "${EXP_DIR}/se_ddr_o3.py" \
    --scope roi --cpu o3 --dram "$dram" "$bin" "$@" \
    >"${case_dir}/run.log" 2>&1
}

PIDS=()
launch() {
  run_case "$@" &
  PIDS+=($!)
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do
    sleep 0.5
  done
}

# 1. Qwen2.5-7B K/V proj (N=512, K=3584, 3.67 MiB weights) sweep M on DDR4-2ch and DDR5-4ch
for dram in ddr4_2ch ddr5_4ch; do
  for m in 1 4 16 32 64; do
    launch "kv_proj_${dram}_m${m}_km0" "$dram" "${BUILD_DIR}/exp1_gem5_roi_elf" "kv_proj" "$m" 512 3584 0 0
  done
done

# 2. KV Handoff Epilogue Ablation on DDR4-2ch & DDR5-4ch (M=64, N=512, K=3584: +Repack vs Fused)
for dram in ddr4_2ch ddr5_4ch; do
  for km in 1 2; do
    launch "kv_handoff_${dram}_m64_km${km}" "$dram" "${BUILD_DIR}/exp1_gem5_roi_elf" "kv_proj" 64 512 3584 0 "$km"
  done
done

# 3. Qwen2.5-7B Full Q proj (N=3584, K=3584, 25.69 MiB weights) on DDR4-2ch (M=1, 16, 64)
for m in 1 16 64; do
  launch "q_proj_ddr4_2ch_m${m}_km0" "ddr4_2ch" "${BUILD_DIR}/exp1_gem5_roi_elf" "q_proj" "$m" 3584 3584 0 0
done

# 4. LIBXSMM 2.0 ACE baseline on Qwen2.5-7B K/V proj (DDR4-2ch, M=1, 16, 64)
if [ "$HAS_LIBXSMM" -eq 1 ]; then
  for m in 1 16 64; do
    launch "libxsmm_kv_ddr4_2ch_m${m}" "ddr4_2ch" "${BUILD_DIR}/exp1_libxsmm_gem5_elf" "kv_proj_libxsmm" "$m" 512 3584
  done
fi

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more gem5 Exp 1A cases failed!" >&2
  for d in "${OUT_DIR}"/*; do
    if [ ! -f "$d/summary.json" ]; then
      echo "--- FAILED: $(basename "$d") ---" >&2
      tail -n 15 "$d/run.log" >&2 || true
    fi
  done
  exit 1
fi

echo "=== [4/4] Aggregating Exp 1A Calibration Results ==="
python3 - "${OUT_DIR}" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
rows = []
for summary in sorted(out_dir.glob("*/summary.json")):
    d = json.loads(summary.read_text())
    tag = summary.parent.name
    ga = d["guest_args"]
    op, m, n, k = ga[0], int(ga[1]), int(ga[2]), int(ga[3])
    km = int(ga[5]) if len(ga) >= 6 else 0
    rm = d["roi_metrics"]
    flops = 2.0 * m * n * k
    roi_ns = rm.get("roi_ns") or 0.0
    gflops = (flops / roi_ns) if roi_ns > 0 else 0.0
    dram_bytes = (rm.get("dram_read_bytes") or 0.0) + (rm.get("dram_write_bytes") or 0.0)
    bw_gb_s = (dram_bytes / roi_ns) if roi_ns > 0 else 0.0
    rows.append({
        "tag": tag,
        "dram": d["settings"]["dram"],
        "op": op,
        "M": m,
        "N": n,
        "K": k,
        "kv_mode": km,
        "roi_cycles": rm.get("num_cycles"),
        "roi_ns": roi_ns,
        "ipc": rm.get("ipc"),
        "dram_read_kib": (rm.get("dram_read_bytes") or 0.0) / 1024.0,
        "dram_write_kib": (rm.get("dram_write_bytes") or 0.0) / 1024.0,
        "eff_gflops": gflops,
        "eff_bw_gb_s": bw_gb_s,
        "row_hit_rate": rm.get("dram_read_row_hit_rate"),
        "avg_lat_ns": rm.get("dram_avg_acc_lat_ns"),
    })

(out_dir / "exp1a_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
header = f"{'Tag':<30} {'DRAM':<9} {'M':>3} {'Cycles':>11} {'ROI(us)':>9} {'GFLOP/s':>8} {'Rd(KiB)':>9} {'Wr(KiB)':>8} {'BW(GB/s)':>8} {'RowHit':>7}"
print(header)
print("-" * len(header))
for r in rows:
    rh = f"{r['row_hit_rate']*100:5.1f}%" if r["row_hit_rate"] is not None else "   N/A"
    print(f"{r['tag']:<30} {r['dram']:<9} {r['M']:>3} {r['roi_cycles']:>11.0f} {r['roi_ns']/1e3:>9.2f} {r['eff_gflops']:>8.1f} {r['dram_read_kib']:>9.1f} {r['dram_write_kib']:>8.1f} {r['eff_bw_gb_s']:>8.2f} {rh:>7}")
PY
