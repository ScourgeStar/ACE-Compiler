#!/usr/bin/env bash
#SBATCH --job-name=ace-p95-build-verify
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --nodelist=hepnode0
#SBATCH --output=/home/hlx/workspace/ACE/ACE-Compiler-p94-carbon/experiments/p94/work_p95/build_verify.log

set -euo pipefail

cd /home/hlx/workspace/ACE/ACE-Compiler-p94-carbon
source scripts/env_hep.sh

echo "=== [1/4] Building ace-opt ==="
"$ACE_NINJA" -C build/ace-framework -j32

echo "=== [2/4] Building gem5-p94-carbon/build/X86/gem5.fast ==="
cd /home/hlx/workspace/ACE/gem5-p94-carbon
PATH="/home/hlx/workspace/ACE/gem5-p94-carbon/.bin:${PATH}" \
PYTHONPATH="/home/hlx/workspace/ACE/gem5-p94-carbon/.bin/pylib${PYTHONPATH:+:${PYTHONPATH}}" \
scons build/X86/gem5.fast -j48 \
  PYTHON_CONFIG=/home/hlx/workspace/ACE/gem5-p94-carbon/.bin/python3-config \
  CXX=/home/hlx/workspace/ACE/gem5-p94-carbon/.bin/g++ \
  --ignore-style

echo "=== [3/4] Running P0 (256-mask + SDE forced transfer) & P1-A (2x2 replay + ace-opt profile) verification ==="
cd /home/hlx/workspace/ACE/ACE-Compiler-p94-carbon
export OMP_NUM_THREADS=8
python3 experiments/p94/run_p95_unified_eval.py verify-p0-p1a \
  --work-dir /home/hlx/workspace/ACE/ACE-Compiler-p94-carbon/experiments/p94/work_p95 \
  --ace-opt /home/hlx/workspace/ACE/ACE-Compiler-p94-carbon/build/ace-framework/tools/ace-opt/ace-opt \
  --sde64 "$ACE_SDE" \
  --workers 8

echo "=== [4/4] Preparing 3 out-of-sample 1P7D locked-hardware calibration probes ==="
python3 experiments/p94/run_p95_unified_eval.py prepare-calib \
  --work-dir /home/hlx/workspace/ACE/ACE-Compiler-p94-carbon/experiments/p94/work_p95

echo "=== P95 BUILD & VERIFY ALL PASSED ==="
