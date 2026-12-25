#!/usr/bin/env bash
#SBATCH --job-name=ace-o3
#SBATCH --partition=hepnodes
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --hint=nomultithread
#SBATCH --output=/home/hlx/workspace/ACE/logs/slurm-%A_%a.out
#SBATCH --error=/home/hlx/workspace/ACE/logs/slurm-%A_%a.err
#
# Standard Slurm array / batch wrapper for ACE-Compiler large-scale experiments on `hep`.
# Note: /etc/slurm/slurm.conf sets DefMemPerCPU=2048 with ConstrainRAMSpace=yes.
#   - Use `--mem=4G` (default above) for zero-weight 7B or H256/H512 gem5 O3 runs.
#   - Override with `sbatch --mem=20G ...` for full non-zero 7B weight gem5 O3 runs.
#   - Valid compute nodes are `hepnode[0-3]` (hepnode1..3 are prioritized automatically).
#
# Usage examples:
#   1) Run a list of commands (one line per Slurm array task) across up to 192/256 cores:
#      sbatch --array=1-$(wc -l < jobs.txt) scripts/slurm_batch_ace.sh jobs.txt
#   2) Allocate a full 64-core compute node for `bench_p8.py`:
#      sbatch --array=1-1 --cpus-per-task=64 --mem=160G scripts/slurm_batch_ace.sh --cmd \
#        "python3 -B experiments/placement/bench_p8.py build/fixture --stage B --jobs 64"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -n "${ACE_REPO_ROOT:-}" && -f "${ACE_REPO_ROOT}/scripts/framework_env.sh" ]]; then
    REPO_ROOT="${ACE_REPO_ROOT}"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/framework_env.sh" ]]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [[ ! -f "${REPO_ROOT}/scripts/framework_env.sh" ]]; then
    REPO_ROOT="/home/hlx/workspace/ACE/ACE-Compiler"
fi

source "${REPO_ROOT}/scripts/framework_env.sh"
cd "${REPO_ROOT}"

export TMPDIR="/tmp/ace-${SLURM_JOB_ID:-$$}-${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

if [[ "${1:-}" == "--cmd" ]]; then
    shift
    exec bash -c "$*"
elif [[ $# -ge 1 && -f "$1" ]]; then
    TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"
    CMD_LINE="$(sed -n "${TASK_ID}p" "$1")"
    if [[ -z "${CMD_LINE}" ]]; then
        echo "No command on line ${TASK_ID} of $1" >&2
        exit 1
    fi
    echo "[$(hostname)] Running task ${TASK_ID}: ${CMD_LINE}"
    exec bash -c "${CMD_LINE}"
else
    echo "Usage: sbatch --array=1-N scripts/slurm_batch_ace.sh <jobs_file> | --cmd '<command>'" >&2
    exit 2
fi
