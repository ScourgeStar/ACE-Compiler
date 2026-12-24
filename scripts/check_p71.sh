#!/usr/bin/env bash
# Recompute the portable evidence. Opt in to raw files and the real queue.
set -euo pipefail
cd "$(dirname "$0")/.."
o3=0
raw=""
while (( $# )); do
  case "$1" in
    --o3) o3=1 ;;
    --raw) raw="${2:?--raw requires the P7 build directory}"; shift ;;
    *) echo "Usage: bash scripts/check_p71.sh [--o3] [--raw BUILD]" >&2; exit 2 ;;
  esac
  shift
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/python:$PWD/tests/framework:$PWD/experiments/placement${PYTHONPATH:+:$PYTHONPATH}"
p=experiments/placement
python3 -B "$p/p71_pairs.py"
if [[ -n "$raw" ]]; then
  python3 -B "$p/p71_pairs.py" --raw "$raw" --json | python3 -B -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    if json.load(f) != json.load(sys.stdin):
        raise SystemExit("P7 raw receipts or work counters changed")
print("Verified all archived P7 two-layer runs against raw evidence")
' "$p/p71_pairs.json"
fi
python3 -B "$p/p71_service.py" --check "$p/p71_service.json"
python3 -B "$p/p71_calibration.py" --check "$p/p71_calibration.json"
tests=(test_p71_pairs test_p71_service test_p71_phase.PhaseTests)
if (( o3 )); then
  source scripts/framework_env.sh
  export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework" JOBS="${JOBS:-4}"
  bash scripts/build_ace_compiler.sh
  python3 -B scripts/check_gem5_sources.py
  export ACE_TEST_P71=1 ACE_TEST_P71_O3=1 ACE_TEST_P6_DRIVERS=1
  tests+=(test_p71_phase.PhaseIntegration test_p7_kernels test_p6_numerics)
fi
python3 -B - "${tests[@]}" <<'PY'
import sys, unittest
suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.skipped or not result.testsRun:
    raise SystemExit(1)
PY
