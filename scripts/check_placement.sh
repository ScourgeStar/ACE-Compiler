#!/usr/bin/env bash
# Compile, validate, and compare BF16 weight policies in an isolated run.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
sim="${ACE_PLACEMENT_GEM5:-$PWD/../gem5-placement/build/X86/gem5.fast}"
if [[ ! -x "$sim" ]]; then
    echo "Set ACE_PLACEMENT_GEM5 to a simulator built with patch 0015" >&2
    exit 1
fi
if [[ $# -eq 2 && "$1" == "--audit" ]]; then
    exec python3 -B experiments/placement/compare.py --audit --out "$2" --simulator "$sim"
fi
if [[ $# -ne 1 || -e "$1" ]]; then
    echo "Usage: bash scripts/check_placement.sh [--audit] RUN_DIRECTORY" >&2
    exit 2
fi
bash scripts/build_ace_compiler.sh
export ACE_TEST_FRAMEWORK=1
for file in tests/framework/test_{placement,placement_integration,cpu_only,layer_skew}.py \
            experiments/placement/test_economics.py; do
    python3 -B "$file" -v
done
ulimit -c 0
python3 -B tests/framework/check_shared_window.py --simulator "$sim"
exec python3 -B experiments/placement/compare.py --simulator "$sim" --out "$1" \
    --jobs "${PLACEMENT_JOBS:-8}"
