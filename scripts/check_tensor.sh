#!/usr/bin/env bash
# Validate the tensor path without a performance campaign.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )); then
    echo "Usage: bash scripts/check_tensor.sh [--sde|--gem5]" >&2
    exit 2
fi
case "${1:-}" in
    ""|--sde|--gem5) ;;
    *) echo "Usage: bash scripts/check_tensor.sh [--sde|--gem5]" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD/python:$PWD/tests/framework${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${1:-}" ]]; then
    exec python3 -B -m unittest -v test_tensor_schedule.TensorScheduleTests
fi
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
bash scripts/build_ace_compiler.sh
python3 -B -m unittest -v test_tensor_schedule
args=()
if [[ "$1" == --gem5 ]]; then
    python3 -B scripts/check_gem5_sources.py
    args+=(--gem5)
fi
work=$(mktemp -d "$PWD/build/verify-tensor.XXXXXXXX")
echo "Tensor verification directory $work/example"
python3 -B tests/framework/check_tensor_path.py "$work/example" "${args[@]}" | tee "$work/check.json"
