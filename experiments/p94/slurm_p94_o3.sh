#!/usr/bin/env bash
#SBATCH -J ace-p94-o3
#SBATCH -p hepnodes
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/home/hlx/workspace/ACE/ACE-Compiler-p94-carbon}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/experiments/p94/work}"
GEM5_BIN="${GEM5_BIN:-/home/hlx/workspace/ACE/gem5-p94-carbon/build/X86/gem5.fast}"

cd "$REPO_ROOT"
source scripts/env_hep.sh

IDX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID required}"
python3 experiments/p94/run_p94_campaign.py run-case \
  --work-dir "$WORK_DIR" \
  --gem5 "$GEM5_BIN" \
  --index "$IDX"
