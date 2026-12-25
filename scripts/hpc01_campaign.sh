#!/usr/bin/env bash
# Dual-host campaign runner for ssh hpc01 (/share/hlx/ACE).
# Supports:
#   1) locked:      0-picosecond cycle-equivalent gem5 O3 sweeps on a fixture built on 13950hx
#   2) native-tiny: build p8tiny natively on hpc01 and run high-concurrency gem5 O3 sweeps
#   3) native-7b:   build 7B fixture natively on hpc01 and run high-concurrency gem5 O3 sweeps
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/framework_env.sh"

MODE="${1:-}"
STAGE="${2:-}"
FIXTURE_DIR="${3:-}"
JOBS="${4:-48}"

if [[ -z "${MODE}" || -z "${STAGE}" || -z "${FIXTURE_DIR}" ]]; then
  echo "Usage: bash scripts/hpc01_campaign.sh <locked|native-tiny|native-7b> <smoke|A|B|C> <fixture_dir> [jobs=48]" >&2
  exit 2
fi

case "${MODE}" in
  locked)
    export ACE_CROSS_HOST_FIXTURE=1
    ;;
  native-tiny)
    python3 -B "${ROOT}/experiments/placement/p8_fixture.py" tiny "${FIXTURE_DIR}"
    ;;
  native-7b)
    python3 -B "${ROOT}/experiments/placement/p8_fixture.py" 7b "${FIXTURE_DIR}"
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected locked, native-tiny, or native-7b)" >&2
    exit 2
    ;;
esac

python3 -B "${ROOT}/experiments/placement/bench_p8.py" "${FIXTURE_DIR}" --stage "${STAGE}" --jobs "${JOBS}"
python3 -B "${ROOT}/experiments/placement/p8_collect.py" "${FIXTURE_DIR}" --stage "${STAGE}" \
  --out "${FIXTURE_DIR}/hpc01_${STAGE}_report.json"
echo "Campaign complete: ${FIXTURE_DIR}/hpc01_${STAGE}_report.json"
