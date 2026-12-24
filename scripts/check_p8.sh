#!/usr/bin/env bash
# Keep the portable checks independent of a gem5 checkout and SDE installation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python:$PWD/tests/framework:$PWD/experiments/placement${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=experiments/placement
tests=(test_p8_analysis test_p8_verify test_p8_campaign)
case "${1:-}" in
  "") ;;
  --sde|--o3)
    source scripts/framework_env.sh
    export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework" ACE_TEST_P8_QUEUE=1
    bash scripts/build_ace_compiler.sh
    tests+=(test_p8_queue)
    ;;
  *) echo "Usage: bash scripts/check_p8.sh [--sde|--o3]" >&2; exit 2 ;;
esac
python3 -B "$p/p8_analysis.py" --check
python3 -B - "${tests[@]}" <<'PY'
import sys, unittest
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:]))
if not result.wasSuccessful() or result.skipped or not result.testsRun:
    raise SystemExit(1)
PY
if [[ -n "${1:-}" ]]; then
  root=$(mktemp -d "$PWD/build/p8-check.XXXXXXXX")
  echo "P8 verification directory $root"
  python3 -B "$p/p8_fixture.py" tiny "$root/tiny"
  python3 -B "$p/p8_fixture.py" sde "$root/tiny"
  if [[ "$1" == "--o3" ]]; then
    python3 -B scripts/check_gem5_sources.py
    python3 -B "$p/bench_p8.py" "$root/tiny" --stage smoke --jobs "${P8_JOBS:-0}"
    python3 -B "$p/p8_collect.py" "$root/tiny" --stage smoke --out "$root/smoke.json"
    python3 -B "$p/p8_collect.py" "$root/tiny" --stage smoke --baseline-report "$p/p8_smoke.json" \
      --compiler-change --out "$root/comparison.json"
    echo "Comparison $root/comparison.json"
  fi
fi
