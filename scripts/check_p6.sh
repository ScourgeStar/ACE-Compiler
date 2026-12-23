#!/usr/bin/env bash
# Full regression includes the frozen P5 compiler, current P6 and new raw evidence checks.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -le 1 && ( $# == 0 || "$1" == "--o3" ) ]] || {
  echo "Usage: bash scripts/check_p6.sh [--o3]" >&2
  exit 2
}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/python:$PWD/tests/framework:$PWD/experiments/placement${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == "--o3" ]]; then
  source scripts/framework_env.sh
  export ACE_TEST_FRAMEWORK=1 ACE_TEST_PATCH_0018=1
  export ACE_TEST_HYBRID_8P=1 ACE_TEST_HYBRID_8P_GEM5=1 ACE_TEST_P6_DRIVERS=1
  export ACE_TEST_P6_DEPLOY=1 ACE_TEST_P6_DEPLOY_GEM5=1 ACE_TEST_P6_RUNTIME=1
  python3 -B scripts/check_gem5_sources.py
fi
bash scripts/check_p5.sh "$@"
p=experiments/placement
python3 -B "$p/p61_cadence_audit.py"
python3 -B "$p/p61_micro.py" --check
python3 -B "$p/p61_head.py"
python3 -B "$p/p61_cpu_head.py"
python3 -B "$p/p61_controller.py"
python3 -B "$p/p61_pairs.py" --check "$p/p61_pairs.json"
python3 -B "$p/p6_qwen7b_service_eval.py" --check
python3 -B "$p/p61_head_sensitivity.py" --check
python3 -B "$p/p61_transfer.py" --check
python3 -B - "$@" <<'PY'
import sys
import unittest
suite = unittest.defaultTestLoader.discover("tests/framework", pattern="test_p6*.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or not result.testsRun or ("--o3" in sys.argv and result.skipped):
    raise SystemExit(1)
PY
