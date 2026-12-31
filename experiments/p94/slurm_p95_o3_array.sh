#!/usr/bin/env bash
#SBATCH --job-name=ace-p95-o3
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=09:00:00
#SBATCH --output=ace-p95-o3-%A_%a.log
set -euo pipefail
PHASE="${1:?Pass run-calib-case or run-eval-case}"
WORK_DIR=$(realpath -e "${2:?Pass the measurement directory created by the build step}")
ROOT=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
cd "$ROOT"
source scripts/framework_env.sh
export TMPDIR="${SLURM_TMPDIR:-/tmp}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GEM5_ROOT="${P95_GEM5_ROOT:-$ROOT/../gem5-p94-carbon}"
GEM5="${P95_GEM5:-$GEM5_ROOT/build/X86/gem5.fast}"
case "$PHASE" in
    run-calib-case) limit=3 ;;
    run-eval-case) limit=12 ;;
    *) echo "Expected run-calib-case or run-eval-case" >&2; exit 2 ;;
esac
[[ "${SLURM_ARRAY_TASK_ID:?Missing array index}" =~ ^[0-9]+$ && "$SLURM_ARRAY_TASK_ID" -lt "$limit" ]]
if [[ -f "$WORK_DIR/simulator.sha256" ]]; then
    sha256sum -c "$WORK_DIR/simulator.sha256"
    [[ $(sha256sum "$GEM5" | cut -d' ' -f1) == "$(head -1 "$WORK_DIR/simulator.sha256" | cut -d' ' -f1)" ]]
fi
python3 -B experiments/p94/run_p95_unified_eval.py "$PHASE" --work-dir "$WORK_DIR" \
    --gem5 "$GEM5" --index "$SLURM_ARRAY_TASK_ID"
