#!/usr/bin/env bash
# Exp 1B: Closed-Loop ACE Prefill + Native DDR DIMM-PIM Decode & Shared-DDR Contention Calibration
#   1) Solo DDR DIMM-PIM Decode sweep (Qwen2.5-7B KV-cache Attention S=128/1024/4096/16384 + linear M=1)
#   2) Two-Request Closed-Loop Overlap Experiment (Request A: Dense ACE Prefill Chunk M=64, N=512, K=3584
#      paired with Request B: Ready DDR DIMM-PIM Decode KV-Attention S=4096 & Q-proj M=1)
#      across: Solo ACE, Solo PIM, Same-Rank Concurrent, Cross-Rank Concurrent,
#              Cross-Channel Concurrent, and Dual-Row-Buffer Upper Bound.
#   3) Re-calibrate DDR5-4ch open_adaptive policy vs DDR4-2ch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp1_calibration"
BUILD_DIR="${REPO_ROOT}/build/exp1b"
OUT_DIR="${EXP_DIR}/results/exp1b"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"

GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
if [ ! -x "$GEM5_BIN" ]; then
  echo "ERROR: Built DDR DIMM-PIM gem5 binary not found at ${GEM5_BIN}" >&2
  exit 1
fi

TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

echo "=== [1/3] Building Exp 1B binaries ==="
"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj \
  "${EXP_DIR}/ace_qwen_kernels.ll" -o "${BUILD_DIR}/ace_qwen_kernels.o"

gcc -O2 -static -std=c11 -DACE_GEM5_ROI -I"${REPO_ROOT}/include" \
  "${EXP_DIR}/exp1_ace_qwen_bench.c" "${BUILD_DIR}/ace_qwen_kernels.o" -lm \
  -o "${BUILD_DIR}/exp1_ace_roi_elf"

gcc -O2 -static -std=c11 \
  "${EXP_DIR}/exp1b_pim_solo_stub.c" \
  -o "${BUILD_DIR}/exp1b_pim_solo_elf"

echo "=== [2/3] Running Closed-Loop ACE + DDR DIMM-PIM Calibration Sweep ==="
rm -rf "${OUT_DIR:?}"/*

run_case() {
  local tag="$1"
  shift
  local case_dir="${OUT_DIR}/${tag}"
  mkdir -p "$case_dir"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$case_dir" "${EXP_DIR}/se_ddr_pim_o3.py" "$@" \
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

# --- Part A: Solo DDR DIMM-PIM Decode sweep (Qwen2.5-7B single-layer KV-Attention QK^T+SV: N=2*S*4_kv_heads, K=128, M=7_q_per_kv) ---
# Wait: for Qwen2.5-7B GQA (28 Q heads, 4 KV heads -> 7 Q heads share each KV head; K+V scan = 2 * S * 4 * 128 = S * 1024 elements)
for dram in ddr4_2ch ddr5_4ch; do
  for S in 128 1024 4096 16384; do
    # Represent full-layer GQA KV scan (K+V = 2 * 4 * S = 8*S rows x 128 dim, M_eff=7 Q heads per KV group)
    N_kv=$((8 * S))
    launch "pim_solo_gqa_${dram}_S${S}" \
      --dram "$dram" --pim-mode solo --pim-granularity rank --pim-bw-mult 4.0 \
      --pim-m 7 --pim-n "$N_kv" --pim-k 128 --pim-chunks 32 --pim-gap-ns 0 \
      "${BUILD_DIR}/exp1b_pim_solo_elf"
  done
  # Linear projection Decode M=1 (kv_proj N=512 K=3584 & q_proj N=3584 K=3584) on DDR DIMM-PIM
  launch "pim_solo_kvproj_${dram}_m1" \
    --dram "$dram" --pim-mode solo --pim-granularity rank --pim-bw-mult 4.0 \
    --pim-m 1 --pim-n 512 --pim-k 3584 --pim-chunks 32 --pim-gap-ns 0 \
    "${BUILD_DIR}/exp1b_pim_solo_elf"
  launch "pim_solo_qproj_${dram}_m1" \
    --dram "$dram" --pim-mode solo --pim-granularity rank --pim-bw-mult 4.0 \
    --pim-m 1 --pim-n 3584 --pim-k 3584 --pim-chunks 64 --pim-gap-ns 0 \
    "${BUILD_DIR}/exp1b_pim_solo_elf"
done

# --- Part B: Two-Request Closed-Loop Concurrent Experiment ---
# Request A: Dense ACE Prefill chunk (Qwen2.5-7B kv_proj M=64, N=512, K=3584, fused epilogue km=0)
# Request B: Ready DDR DIMM-PIM Decode (Qwen2.5-7B 1-layer GQA S=16384 = 32 MiB KV scan OR Q-proj M=1 = 25.7 MiB)
for dram in ddr4_2ch ddr5_4ch; do
  # ACE Prefill solo baseline (no PIM)
  launch "pair_ace_solo_${dram}" \
    --dram "$dram" --pim-mode none \
    "${BUILD_DIR}/exp1_ace_roi_elf" kv_proj 64 512 3584 0 0

  # Concurrent modes pairing ACE Prefill (M=64, 512x3584) with PIM Decode Q-proj (M=1, 3584x3584, 25.7 MiB)
  for mode in same_rank cross_rank cross_channel dual_row_buffer; do
    launch "pair_qproj_${dram}_${mode}" \
      --dram "$dram" --pim-mode "$mode" --pim-granularity rank --pim-bw-mult 4.0 \
      --pim-m 1 --pim-n 3584 --pim-k 3584 --pim-chunks 64 --pim-gap-ns 200 \
      "${BUILD_DIR}/exp1_ace_roi_elf" kv_proj 64 512 3584 0 0
  done

  # Also test PIM Decode GQA S=16384 (32 MiB KV scan) concurrently with ACE Prefill
  for mode in same_rank cross_rank cross_channel dual_row_buffer; do
    launch "pair_gqa16k_${dram}_${mode}" \
      --dram "$dram" --pim-mode "$mode" --pim-granularity rank --pim-bw-mult 4.0 \
      --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 200 \
      "${BUILD_DIR}/exp1_ace_roi_elf" kv_proj 64 512 3584 0 0
  done
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more Exp 1B cases failed!" >&2
  for d in "${OUT_DIR}"/*; do
    if [ ! -f "$d/summary.json" ]; then
      echo "--- FAILED: $(basename "$d") ---" >&2
      tail -n 15 "$d/run.log" >&2 || true
    fi
  done
  exit 1
fi

echo "=== [3/3] Aggregating Exp 1B Results ==="
python3 - "${OUT_DIR}" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
rows = {}
for s in sorted(out_dir.glob("*/summary.json")):
    d = json.loads(s.read_text())
    rows[s.parent.name] = d

(out_dir / "exp1b_all.json").write_text(json.dumps(rows, indent=2) + "\n")

print("=== PART A: Solo DDR DIMM-PIM Decode Calibration ===")
print(f"{'Case':<34} {'DRAM':<9} {'PIM(us)':>10} {'Mat(MiB)':>9} {'EffBW(GB/s)':>11} {'CA_Cmds':>8} {'DQ(KiB)':>8}")
print("-" * 96)
for name, d in rows.items():
    if not name.startswith("pim_solo_"):
        continue
    pim_us = d["pim_roi_ns"] / 1e3
    mat_b = d["pim_launch_info"].get("total_matrix_bytes", 0)
    eff_bw = (mat_b / d["pim_roi_ns"]) if d["pim_roi_ns"] > 0 else 0.0
    rm = d["roi_metrics"]
    print(f"{name:<34} {d['settings']['dram']:<9} {pim_us:>10.2f} {mat_b/(1024**2):>9.2f} {eff_bw:>11.2f} {rm.get('pim_ca_bus_cmds',0):>8.0f} {rm.get('pim_dq_transfer_bytes',0)/1024:>8.1f}")

print("\n=== PART B: Closed-Loop 2-Request Overlap (ACE Prefill + DDR DIMM-PIM Decode) ===")
print(f"{'Case':<36} {'ACE(us)':>9} {'PIM(us)':>9} {'Make(us)':>9} {'Serial':>9} {'Ideal':>9} {'Speedup':>8} {'RowConf':>8} {'HostBlk':>8}")
print("-" * 116)
for dram in ("ddr4_2ch", "ddr5_4ch"):
    ace_solo = rows[f"pair_ace_solo_{dram}"]["ace_roi_ns"] / 1e3
    for wl, solo_key in (("qproj", f"pim_solo_qproj_{dram}_m1"), ("gqa16k", f"pim_solo_gqa_{dram}_S16384")):
        pim_solo = rows[solo_key]["pim_roi_ns"] / 1e3
        t_serial = ace_solo + pim_solo
        t_ideal = max(ace_solo, pim_solo)
        for mode in ("same_rank", "cross_rank", "cross_channel", "dual_row_buffer"):
            k = f"pair_{wl}_{dram}_{mode}"
            d = rows[k]
            ace_u = d["ace_roi_ns"] / 1e3
            pim_u = d["pim_roi_ns"] / 1e3
            mk_u = d["combined_makespan_ns"] / 1e3
            spd = t_serial / mk_u if mk_u > 0 else 0.0
            rm = d["roi_metrics"]
            print(f"{k:<36} {ace_u:>9.2f} {pim_u:>9.2f} {mk_u:>9.2f} {t_serial:>9.2f} {t_ideal:>9.2f} {spd:>7.2f}x {rm.get('pim_row_conflicts_caused',0):>8.0f} {rm.get('host_pkts_blocked_by_pim',0):>8.0f}")
PY
