#!/usr/bin/env bash
# Validate the portable evidence and rebuild the entire analytical replay.
# --o3 also compiles a fresh deployment and exercises the simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  "") ;;
  --o3) source scripts/framework_env.sh
        export ACE_TEST_FRAMEWORK=1 ACE_TEST_P5_CADENCE=1
        export ACE_TEST_DEPLOY_GEM5=1 ACE_TEST_DISPATCH_GEM5=1 ;;
  *) echo "Usage: bash scripts/check_p5.sh [--o3]" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/python:$PWD/tests/framework${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p build
work=$(mktemp -d "$PWD/build/p5-check.XXXXXXXX")
p=experiments/placement
echo "Validation directory $work"
python3 -B "$p/p4_report.py" --check
python3 -B "$p/p5_projection.py" --out "$work/projection" --rerun
python3 -B "$p/p5_trace_tuning.py" --check "$p/p5_trace_tuning.json"
python3 -B "$p/p5_windows.py" --check "$p/p5_windows.json"
python3 -B "$p/p5_replica_export.py" --out "$work/replicas"
python3 -B "$p/p5_replica_windows.py"
python3 -B "$p/p5_replica_confirm_audit.py"
python3 -B "$p/p5_channels.py"
python3 -B "$p/p5_cadence_report.py" score --out "$work/validation.json"
python3 -B -m ace_compiler fit-cadence --config "$p/p5_depth28_config.json" \
  --design "$p/p5_design.json" --training "$p/p5_depth28_train.json" --out "$work/plan.json"
python3 -B -m ace_compiler recommend --config "$p/p5_7b_config.json" \
  --profile "$p/p5_7b_profile.json" --measured-only --cores 9 --slots 5 \
  --rows 64 --kv 129 --out "$work/two-layer.json"
for cores in 5 9; do
  python3 -B -m ace_compiler recommend --config models/qwen2.5-7b.json \
    --shape-calibration "$work/projection/combined.json" --cores "$cores" --slots 5 \
    --rows 64 --kv 129 --memory-gib 32 --out "$work/analytical-$cores.json"
done
python3 -B -m unittest -v test_p5_cadence test_p5_pair_audit test_replica_windows \
  test_p5_replica test_p5_depth_quality test_p5_quality test_p5_trace_tuning \
  test_p5_windows test_p4_evidence test_p4_provenance test_p4_projection test_deployment test_dispatch
