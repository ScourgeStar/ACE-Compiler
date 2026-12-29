#!/usr/bin/env bash
#SBATCH --job-name=p93_cal5a
#SBATCH --partition=hepnodes
#SBATCH --array=0-12
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/home/hlx/workspace/ACE/.scratch_p93/calib_5a/slurm_%A_%a.log

set -euo pipefail
cd /home/hlx/workspace/ACE/ACE-Compiler-p93-carbon
source scripts/framework_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B experiments/p93/calibrate_wave.py run-case \
    /home/hlx/workspace/ACE/.scratch_p93/calib_5a "${SLURM_ARRAY_TASK_ID}"
