#!/usr/bin/env bash
#SBATCH --job-name=ace-p95-build-verify
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=ace-p95-build-%j.log
set -euo pipefail

# Slurm copies the script to a spool directory. Resolve the submitting checkout.
ROOT=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
WORK_DIR=$(realpath -m "${1:?Pass a fresh measurement directory}")
if [[ -e "$WORK_DIR" ]]; then
    echo "Use a new work directory, existing path: $WORK_DIR" >&2
    exit 2
fi
cd "$ROOT"
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="${ACE_COMPILER_BUILD_DIR:-$ROOT/build/ace-framework}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
GEM5_ROOT="${P95_GEM5_ROOT:-$ROOT/../gem5-p94-carbon}"
GEM5="${P95_GEM5:-$GEM5_ROOT/build/X86/gem5.fast}"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"
if [[ "${P95_BUILD_GEM5:-0}" == 1 ]]; then
    python3 -B scripts/check_gem5_sources.py --coopt --gem5 "$GEM5_ROOT"
    (
        cd "$GEM5_ROOT"
        PATH="$PWD/.bin:$PATH" PYTHONPATH="$PWD/.bin/pylib${PYTHONPATH:+:$PYTHONPATH}" \
        scons build/X86/gem5.fast -j"$WORKERS" PYTHON_CONFIG="$PWD/.bin/python3-config" \
              CXX="$PWD/.bin/g++" --ignore-style
    )
fi
[[ -x "$GEM5" ]] || { echo "Missing gem5 at $GEM5" >&2; exit 2; }
bash scripts/build_ace_compiler.sh
mkdir -p "$(dirname "$WORK_DIR")"
mkdir "$WORK_DIR"
git rev-parse HEAD > "$WORK_DIR/build_revision.txt"
sha256sum "$GEM5" sim/se_ace_pim.py > "$WORK_DIR/simulator.sha256"
python3 -B experiments/p94/run_p95_unified_eval.py verify-p0-p1a \
    --work-dir "$WORK_DIR" --ace-opt "$ACE_COMPILER_BUILD_DIR/tools/ace-opt/ace-opt" \
    --sde64 "$ACE_SDE" --workers "$WORKERS"
python3 -B experiments/p94/run_p95_unified_eval.py prepare-calib --work-dir "$WORK_DIR"
