#!/usr/bin/env bash
#SBATCH --job-name=ace-p95-o3
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G

set -euo pipefail

PHASE="${1:?Expected run-calib-case or run-eval-case}"
WORK_DIR="${2:-/home/hlx/workspace/ACE/ACE-Compiler-p94-carbon/experiments/p94/work_p95}"

cd /home/hlx/workspace/ACE/ACE-Compiler-p94-carbon
source scripts/env_hep.sh

python3 experiments/p94/run_p95_unified_eval.py "$PHASE" \
  --work-dir "$WORK_DIR" \
  --gem5 /home/hlx/workspace/ACE/gem5-p94-carbon/build/X86/gem5.fast \
  --index "$SLURM_ARRAY_TASK_ID"
