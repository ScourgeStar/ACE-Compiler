#!/usr/bin/env bash
# Run alongside bench_p8.py. Preserve each checked snapshot, stop when its file lock is released.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 3 && -f "$1/campaign.lock" && -f "$1/fixture.json" ]] || {
  echo 'Usage: bash scripts/follow_p8.sh FIXTURE STAGE NEW_REPORT_DIR' >&2
  exit 2
}
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=$1
stage=$2
reports=$3
mkdir "$reports"
exec 9<"$dir/campaign.lock"
p=experiments/placement/p8_collect.py
previous=-1
while ! flock -n 9; do
  count=$(find "$dir/runs" -type f -name receipt.json | wc -l)
  if [[ $count != "$previous" ]]; then
    snapshot="$reports/snapshot-$count.json"
    python3 -B "$p" "$dir" --stage "$stage" --partial --out "$snapshot"
    previous=$count
  fi
  sleep 60
done
# Do not produce a complete archive if a job failed or the requested set is partial.
python3 -B "$p" "$dir" --stage "$stage" --out "$reports/complete.json"
python3 -B "$p" "$dir" --stage "$stage" --check "$reports/complete.json"
echo "Verified $reports/complete.json"
