#!/usr/bin/env bash
# Build and verify P8.7 auto-plan unit + SDE tests on hep via Slurm.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "--dry-run" ]]; then
    echo "[dry-run] srun --partition=hepnodes -c 8 --mem=16G bash -c 'source scripts/framework_env.sh && ACE_TEST_FRAMEWORK=1 python3 -B -m unittest -v tests.framework.test_p87_auto_plan tests.framework.test_p86_movement'"
    exit 0
fi

srun --partition=hepnodes -c 8 --mem=16G --time=00:15:00 bash -c '
    source scripts/framework_env.sh
    export ACE_TEST_FRAMEWORK=1
    python3 -B -m unittest -v tests.framework.test_p87_auto_plan tests.framework.test_p86_movement
'
