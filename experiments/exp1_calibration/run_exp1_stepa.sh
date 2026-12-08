#!/usr/bin/env bash
# Exp 1 Step A Refinements:
#   1) K-blocking (k_block=512, 1024 vs unblocked) + TileFlow on-demand packing ablation
#   2) Native hardware-fused TCVTROWPS2BF16L/H + VPORD KV-layout epilogue (kv_mode=3 vs km0/1/2)
#   3) Fair outer-tiled LIBXSMM 2.0 ACE1 baseline (gem5 O3 + SDE) & oneDNN 3.14 AVX10_2_ACE (SDE mix)
#   4) Exp 1B DDR DIMM-PIM architecture sensitivity sweep:
#        granularity in {rank, bank_group, all_bank} x pim_bw_mult in {2.0, 4.0, 8.0}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EXP_DIR="${REPO_ROOT}/experiments/exp1_calibration"
BUILD_DIR="${REPO_ROOT}/build/exp1_stepa"
OUT_DIR="${EXP_DIR}/results/stepa"
mkdir -p "$BUILD_DIR" "$OUT_DIR"

source "${REPO_ROOT}/scripts/env_13950hx.sh"
GEM5_BIN="${ACE_GEM5_ROOT}/build/X86/gem5.fast"
TASKSET_PREFIX="${ACE_TASKSET:-taskset -c 16-31}"

echo "=== [1/5] Compiling upgraded ACE kernels, tiled LIBXSMM, and oneDNN 3.14 ==="
"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=asm \
  "${EXP_DIR}/ace_qwen_kernels.ll" -o "${BUILD_DIR}/ace_qwen_kernels.s"

"$ACE_LLC" -O=3 -mtriple=x86_64-unknown-linux-gnu -mattr=+acev1,+avx10.2 \
  -verify-machineinstrs -filetype=obj \
  "${EXP_DIR}/ace_qwen_kernels.ll" -o "${BUILD_DIR}/ace_qwen_kernels.o"

echo "Emitted ACE instruction counts in ace_qwen_kernels.s:"
grep -ic "top2bf16ps" "${BUILD_DIR}/ace_qwen_kernels.s" | xargs echo "  top2bf16ps:"
grep -ic "tcvtrowps2bf16" "${BUILD_DIR}/ace_qwen_kernels.s" | xargs echo "  tcvtrowps2bf16:"
grep -ic "tilemovrow" "${BUILD_DIR}/ace_qwen_kernels.s" | xargs echo "  tilemovrow:"

gcc -O2 -std=c11 -I"${REPO_ROOT}/include" \
  "${EXP_DIR}/exp1_ace_qwen_bench.c" "${BUILD_DIR}/ace_qwen_kernels.o" -lm \
  -o "${BUILD_DIR}/exp1_ace_sde"

gcc -O2 -static -std=c11 -DACE_GEM5_ROI -I"${REPO_ROOT}/include" \
  "${EXP_DIR}/exp1_ace_qwen_bench.c" "${BUILD_DIR}/ace_qwen_kernels.o" -lm \
  -o "${BUILD_DIR}/exp1_ace_gem5"

gcc -O2 -static -std=c11 \
  "${EXP_DIR}/exp1b_pim_solo_stub.c" -o "${BUILD_DIR}/exp1b_pim_solo_elf"

HAS_LIBXSMM=0
if [ -f "${ACE_LIBXSMM_ROOT}/lib/libxsmm.a" ]; then
  gcc -O2 -std=c11 -I"${REPO_ROOT}/include" -I"${ACE_LIBXSMM_ROOT}/include" \
    "${EXP_DIR}/exp1_libxsmm_tiled_bench.c" "${ACE_LIBXSMM_ROOT}/lib/libxsmm.a" -lm -lpthread -ldl \
    -o "${BUILD_DIR}/exp1_libxsmm_tiled_sde"
  gcc -O2 -static -std=c11 -DACE_GEM5_ROI -I"${REPO_ROOT}/include" -I"${ACE_LIBXSMM_ROOT}/include" \
    "${EXP_DIR}/exp1_libxsmm_tiled_bench.c" "${ACE_LIBXSMM_ROOT}/lib/libxsmm.a" -lm -lpthread -ldl \
    -o "${BUILD_DIR}/exp1_libxsmm_tiled_gem5"
  HAS_LIBXSMM=1
fi

HAS_ONEDNN=0
if [ -f "${ACE_ONEDNN_ROOT}/build/src/libdnnl.a" ]; then
  gcc -O2 -std=c11 -I"${REPO_ROOT}/include" \
    -I"${ACE_ONEDNN_ROOT}/build/include" -I"${ACE_ONEDNN_ROOT}/oneDNN-3.14/include" \
    -c "${EXP_DIR}/exp1_onednn_bench.c" -o "${BUILD_DIR}/exp1_onednn_bench.o"
  g++ -O2 -static -pthread -fopenmp "${BUILD_DIR}/exp1_onednn_bench.o" \
    "${ACE_ONEDNN_ROOT}/build/src/libdnnl.a" -ldl -lm \
    -o "${BUILD_DIR}/exp1_onednn_sde"
  HAS_ONEDNN=1
fi

echo "=== [2/5] Gate 1: Intel SDE (-future-ag) Functional Verification & oneDNN/LIBXSMM Mix ==="
# Verify K-blocking (kb=512, 1024), TileFlow on-demand pack (pack_mode=1), and hardware-fused TCVTROWPS2BF16 (kv_mode=3)
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp1_ace_sde" kv_kblk512  64 512 1024 1 0 512 0
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp1_ace_sde" kv_kblk1024 64 512 1536 1 0 1024 0
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp1_ace_sde" kv_tf_pack  64 512 1024 1 0 512 1
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp1_ace_sde" kv_tcvt_km3 64 512 1024 1 3 512 0
"$ACE_SDE" -future-ag -- "${BUILD_DIR}/exp1_ace_sde" kv_tcvt_tf  64 512 1024 1 3 512 1

if [ "$HAS_LIBXSMM" -eq 1 ]; then
  "$ACE_SDE" -future-ag -omix "${OUT_DIR}/sde_libxsmm_m64.mix" -- \
    "${BUILD_DIR}/exp1_libxsmm_tiled_sde" kv_proj 64 512 1024 1 512 64
  echo "LIBXSMM tiled SDE TOP2BF16PS count:"
  grep -E "^(TOP2BF16PS|TILEMOVROW|total)" "${OUT_DIR}/sde_libxsmm_m64.mix" | head -n 5 || true
fi

if [ "$HAS_ONEDNN" -eq 1 ]; then
  for m in 1 16 32 64; do
    ONEDNN_MAX_CPU_ISA=AVX10_2_ACE "$ACE_SDE" -future-ag -omix "${OUT_DIR}/sde_onednn_m${m}.mix" -- \
      "${BUILD_DIR}/exp1_onednn_sde" kv_proj "$m" 512 3584 0 | tee "${OUT_DIR}/sde_onednn_m${m}.log"
  done
  # Also collect SDE mix for our ACE-Compiler K-blocked kv_mode=3 at M=64, N=512, K=3584
  "$ACE_SDE" -future-ag -omix "${OUT_DIR}/sde_ace_kblk512_tcvt_m64.mix" -- \
    "${BUILD_DIR}/exp1_ace_sde" kv_proj 64 512 3584 0 3 512 0
fi

echo "=== [3/5] Gate 2A: gem5 O3 K-Blocking, TCVTROWPS2BF16 Epilogue, TileFlow Pack & Tiled LIBXSMM ==="
rm -rf "${OUT_DIR}/gem5_ace" "${OUT_DIR}/gem5_sens"
mkdir -p "${OUT_DIR}/gem5_ace" "${OUT_DIR}/gem5_sens"

run_ace() {
  local tag="$1"
  local dram="$2"
  local bin="$3"
  shift 3
  local d="${OUT_DIR}/gem5_ace/${tag}"
  mkdir -p "$d"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "${EXP_DIR}/se_ddr_o3.py" \
    --scope roi --cpu o3 --dram "$dram" "$bin" "$@" >"${d}/run.log" 2>&1
}

run_pim() {
  local tag="$1"
  shift
  local d="${OUT_DIR}/gem5_sens/${tag}"
  mkdir -p "$d"
  # shellcheck disable=SC2086
  $TASKSET_PREFIX "$GEM5_BIN" -d "$d" "${EXP_DIR}/se_ddr_pim_o3.py" "$@" >"${d}/run.log" 2>&1
}

PIDS=()
launch() {
  "$@" &
  PIDS+=($!)
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do
    sleep 0.5
  done
}

# A1. K-blocking & TCVTROWPS2BF16 Hardware-Fused KV Epilogue on Qwen2.5-7B kv_proj (M=64, N=512, K=3584)
for dram in ddr4_2ch ddr5_4ch; do
  # K-blocking sweep (kv_mode=0 FP32 output)
  launch run_ace "kv_${dram}_m64_kb512_km0"  "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 0 512 0
  launch run_ace "kv_${dram}_m64_kb1024_km0" "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 0 1024 0
  # Hardware-fused TCVTROWPS2BF16L/H + VPORD PIM KV epilogue (kv_mode=3) with K-blocking
  launch run_ace "kv_${dram}_m64_kb512_km3"  "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0
  launch run_ace "kv_${dram}_m64_kb1024_km3" "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 1024 0
  launch run_ace "kv_${dram}_m64_kb0_km3"    "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 0 0
  # TileFlow fine-grained on-demand A packing (pack_mode=1) vs coarse upfront packing (pack_mode=2) in ROI
  launch run_ace "kv_${dram}_m64_kb512_pack_ondemand" "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 1
  launch run_ace "kv_${dram}_m64_kb512_pack_upfront"  "$dram" "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 2
done

# A2. K-blocking on full q_proj (M=64, N=3584, K=3584) DDR4-2ch & DDR5-4ch
launch run_ace "qproj_ddr4_2ch_m64_kb512"  ddr4_2ch "${BUILD_DIR}/exp1_ace_gem5" q_proj 64 3584 3584 0 0 512 0
launch run_ace "qproj_ddr5_4ch_m64_kb512"  ddr5_4ch "${BUILD_DIR}/exp1_ace_gem5" q_proj 64 3584 3584 0 0 512 0

# A3. Fair outer-tiled LIBXSMM 2.0 ACE1 baseline (M=16, 32, 64; N=512, K=3584; K_blk=512, N_blk=64)
if [ "$HAS_LIBXSMM" -eq 1 ]; then
  for m in 16 32 64; do
    launch run_ace "libxsmm_tiled_ddr4_2ch_m${m}" ddr4_2ch "${BUILD_DIR}/exp1_libxsmm_tiled_gem5" kv_proj "$m" 512 3584 0 512 64
    launch run_ace "libxsmm_tiled_ddr5_4ch_m${m}" ddr5_4ch "${BUILD_DIR}/exp1_libxsmm_tiled_gem5" kv_proj "$m" 512 3584 0 512 64
  done
fi

echo "=== [4/5] Gate 2B: Exp 1B DDR DIMM-PIM Sensitivity Sweep (granularity x bw_mult) ==="
# Also run half-channel ACE K-blocked TCVT baseline for isolated_channel overlap calculation!
launch run_pim "ace_iso_ddr4_1ch_kb512_km3" --dram ddr4_1ch --pim-mode none "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0
launch run_pim "ace_iso_ddr5_2ch_kb512_km3" --dram ddr5_2ch --pim-mode none "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0
launch run_pim "ace_solo_ddr4_2ch_kb512_km3" --dram ddr4_2ch --pim-mode none "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0
launch run_pim "ace_solo_ddr5_4ch_kb512_km3" --dram ddr5_4ch --pim-mode none "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0

# Sweep granularity in {rank, bank_group, all_bank} at bw_mult=4.0, and bw_mult in {2.0, 4.0, 8.0} at rank
for gran in rank bank_group all_bank; do
  for dram in ddr4_2ch ddr5_4ch; do
    launch run_pim "pim_solo_gqa16k_${dram}_${gran}_bw4" \
      --dram "$dram" --pim-mode solo --pim-granularity "$gran" --pim-bw-mult 4.0 \
      --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 0 \
      "${BUILD_DIR}/exp1b_pim_solo_elf"
    launch run_pim "pim_solo_qproj_${dram}_${gran}_bw4" \
      --dram "$dram" --pim-mode solo --pim-granularity "$gran" --pim-bw-mult 4.0 \
      --pim-m 1 --pim-n 3584 --pim-k 3584 --pim-chunks 64 --pim-gap-ns 0 \
      "${BUILD_DIR}/exp1b_pim_solo_elf"
    # Closed-loop overlap with K-blocked TCVT ACE Prefill under same_rank
    launch run_pim "pair_gqa16k_${dram}_${gran}_bw4_samerank" \
      --dram "$dram" --pim-mode same_rank --pim-granularity "$gran" --pim-bw-mult 4.0 \
      --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 200 \
      "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0
  done
  # Half-channel PIM solo for isolated_channel overlap
  launch run_pim "pim_iso_gqa16k_ddr4_1ch_${gran}_bw4" \
    --dram ddr4_1ch --pim-mode solo --pim-granularity "$gran" --pim-bw-mult 4.0 \
    --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 0 \
    "${BUILD_DIR}/exp1b_pim_solo_elf"
  launch run_pim "pim_iso_gqa16k_ddr5_2ch_${gran}_bw4" \
    --dram ddr5_2ch --pim-mode solo --pim-granularity "$gran" --pim-bw-mult 4.0 \
    --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 0 \
    "${BUILD_DIR}/exp1b_pim_solo_elf"
done

for bw in 2.0 8.0; do
  btag="${bw%.0}"
  for dram in ddr4_2ch ddr5_4ch; do
    launch run_pim "pim_solo_gqa16k_${dram}_rank_bw${btag}" \
      --dram "$dram" --pim-mode solo --pim-granularity rank --pim-bw-mult "$bw" \
      --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 0 \
      "${BUILD_DIR}/exp1b_pim_solo_elf"
    launch run_pim "pim_solo_qproj_${dram}_rank_bw${btag}" \
      --dram "$dram" --pim-mode solo --pim-granularity rank --pim-bw-mult "$bw" \
      --pim-m 1 --pim-n 3584 --pim-k 3584 --pim-chunks 64 --pim-gap-ns 0 \
      "${BUILD_DIR}/exp1b_pim_solo_elf"
    launch run_pim "pair_gqa16k_${dram}_rank_bw${btag}_samerank" \
      --dram "$dram" --pim-mode same_rank --pim-granularity rank --pim-bw-mult "$bw" \
      --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 200 \
      "${BUILD_DIR}/exp1_ace_gem5" kv_proj 64 512 3584 0 3 512 0
  done
  launch run_pim "pim_iso_gqa16k_ddr5_2ch_rank_bw${btag}" \
    --dram ddr5_2ch --pim-mode solo --pim-granularity rank --pim-bw-mult "$bw" \
    --pim-m 7 --pim-n 131072 --pim-k 128 --pim-chunks 64 --pim-gap-ns 0 \
    "${BUILD_DIR}/exp1b_pim_solo_elf"
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more Step A gem5 cases failed!" >&2
  for d in "${OUT_DIR}"/gem5_ace/* "${OUT_DIR}"/gem5_sens/*; do
    if [ -d "$d" ] && [ ! -f "$d/summary.json" ]; then
      echo "--- FAILED: $d ---" >&2
      tail -n 15 "$d/run.log" >&2 || true
    fi
  done
  exit 1
fi

echo "=== [5/5] Aggregating Step A Calibration Results ==="
python3 - "${OUT_DIR}" <<'PY'
import json, re, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
ace_rows = []
for s in sorted((out_dir / "gem5_ace").glob("*/summary.json")):
    d = json.loads(s.read_text())
    tag = s.parent.name
    ga = d["guest_args"]
    op, m, n, k = ga[0], int(ga[1]), int(ga[2]), int(ga[3])
    rm = d["roi_metrics"]
    roi_ns = rm.get("roi_ns") or 0.0
    flops = 2.0 * m * n * k
    gflops = (flops / roi_ns) if roi_ns > 0 else 0.0
    rd_kib = (rm.get("dram_read_bytes") or 0.0) / 1024.0
    wr_kib = (rm.get("dram_write_bytes") or 0.0) / 1024.0
    bw = ((rm.get("dram_read_bytes") or 0.0) + (rm.get("dram_write_bytes") or 0.0)) / roi_ns if roi_ns > 0 else 0.0
    ace_rows.append({
        "tag": tag, "dram": d["settings"]["dram"], "M": m, "N": n, "K": k,
        "cycles": rm.get("num_cycles"), "roi_us": roi_ns / 1e3, "gflops": gflops,
        "rd_kib": rd_kib, "wr_kib": wr_kib, "bw_gb_s": bw,
        "row_hit": rm.get("dram_read_row_hit_rate"),
    })

sens_rows = {}
for s in sorted((out_dir / "gem5_sens").glob("*/summary.json")):
    sens_rows[s.parent.name] = json.loads(s.read_text())

sde_mix = {}
for mf in sorted(out_dir.glob("sde_*.mix")):
    txt = mf.read_text(errors="replace")
    def grab(name):
        m = re.search(rf"^{re.escape(name)}\s+(\d+)", txt, re.MULTILINE)
        return int(m.group(1)) if m else 0
    sde_mix[mf.stem] = {
        "total_ins": grab("*total"),
        "top2bf16ps": grab("TOP2BF16PS"),
        "vdpbf16ps": grab("VDPBF16PS"),
        "tilemovrow": grab("TILEMOVROW"),
        "tcvtrowps2bf16h": grab("TCVTROWPS2BF16H"),
        "tcvtrowps2bf16l": grab("TCVTROWPS2BF16L"),
    }

(out_dir / "stepa_summary.json").write_text(
    json.dumps({"ace": ace_rows, "sens": sens_rows, "sde_mix": sde_mix}, indent=2) + "\n"
)

print("\n=== Step A1: K-Blocking, TCVTROWPS2BF16 KV Epilogue, TileFlow Packing & Tiled LIBXSMM (gem5 O3) ===")
print(f"{'Tag':<38} {'DRAM':<9} {'M':>3} {'ROI(us)':>9} {'GFLOP/s':>8} {'Rd(KiB)':>9} {'Wr(KiB)':>8} {'BW(GB/s)':>8}")
print("-" * 100)
for r in ace_rows:
    print(f"{r['tag']:<38} {r['dram']:<9} {r['M']:>3} {r['roi_us']:>9.2f} {r['gflops']:>8.1f} {r['rd_kib']:>9.1f} {r['wr_kib']:>8.1f} {r['bw_gb_s']:>8.2f}")

print("\n=== Step A2: SDE Dynamic Instruction Mix (oneDNN 3.14 AVX10_2_ACE vs LIBXSMM vs ACE-Compiler) ===")
for k, v in sde_mix.items():
    print(f"  {k:<32} total={v['total_ins']:>10} top2bf16ps={v['top2bf16ps']:>7} vdpbf16ps={v['vdpbf16ps']:>7} tcvtH={v['tcvtrowps2bf16h']:>5} tcvtL={v['tcvtrowps2bf16l']:>5}")

print("\n=== Step A3: Exp 1B DDR DIMM-PIM Sensitivity Sweep ===")
print(f"{'Case':<42} {'ACE(us)':>9} {'PIM(us)':>9} {'Make(us)':>9} {'RowConf':>8} {'HostBlk':>8}")
print("-" * 92)
for k, d in sorted(sens_rows.items()):
    rm = d["roi_metrics"]
    print(f"{k:<42} {d['ace_roi_ns']/1e3:>9.2f} {d['pim_roi_ns']/1e3:>9.2f} {d['combined_makespan_ns']/1e3:>9.2f} {rm.get('pim_row_conflicts_caused',0):>8.0f} {rm.get('host_pkts_blocked_by_pim',0):>8.0f}")
PY
