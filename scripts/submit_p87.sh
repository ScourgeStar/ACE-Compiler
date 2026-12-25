#!/usr/bin/env bash
# Run full P8.2-P8.7 unit + live Intel SDE verification on hep via Slurm.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SUITES="tests.framework.test_p82_compiler_profile tests.framework.test_p86_movement tests.framework.test_p87_auto_plan"

if [[ "${1:-}" == "--dry-run" ]]; then
    echo "[dry-run] srun --partition=hepnodes -c 8 --mem=16G bash -c 'source scripts/framework_env.sh && ACE_TEST_FRAMEWORK=1 python3 -B -m unittest -v $SUITES'"
    exit 0
fi

srun --partition=hepnodes -c 8 --mem=16G --time=00:20:00 bash -c "
    source scripts/framework_env.sh
    export ACE_TEST_FRAMEWORK=1
    python3 -B -m unittest -v $SUITES
"
