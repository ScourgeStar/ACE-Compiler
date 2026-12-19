#!/usr/bin/env bash
# Start all measurements in a new directory. Never merge partial runs.
set -euo pipefail
if [[ $# != 1 || -z $1 || $1 == -* ]]; then
    echo "Usage: bash scripts/check_calibration.sh NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
mkdir -p -- "$(dirname "$1")"
mkdir -- "$1"
work="$(cd "$1" && pwd)"
cd "$(dirname "$0")/.."
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
export OPENBLAS_NUM_THREADS=1
bash scripts/build_ace_compiler.sh >"$work/build.log" 2>&1
echo "Calibration directory $work"
here="$PWD/experiments/calibration"
run_components() {
    python3 -B "$here/ace/run.py" --out "$work/ace"
    python3 -B "$here/ddr/run.py" --out "$work/ddr"
    python3 -B "$here/pim/run.py" --out "$work/pim" --jobs 2
    bash "$here/onednn/run.sh" "$work/onednn"
    python3 -B "$here/projection.py" --out "$work/projection" --jobs 2
}
run_components >"$work/components.log" 2>&1 &
component_pid=$!
status=0
python3 -B "$here/serving.py" --out "$work/serving" --jobs 3 >"$work/serving.log" 2>&1 || status=1
wait "$component_pid" || status=1
if ((status)); then
    tail -20 "$work/components.log" "$work/serving.log" >&2
    exit 1
fi
python3 -B "$here/projection.py" --audit --out "$work/projection"
python3 -B "$here/serving.py" --audit --out "$work/serving"
python3 -B "$here/summary.py" "$work" >"$work/summary.md"
cat "$work/summary.md"
