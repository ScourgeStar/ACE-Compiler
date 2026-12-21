#!/usr/bin/env bash
# Reproduce the TP4 checkpoint check without copying model data into the repo.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: bash scripts/check_qwen7b_tp.sh MODEL NEW_DIRECTORY" >&2
    exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/scripts/framework_env.sh"
model=$1
work=$2
test -f "$model/config.json" && test -f "$model/tokenizer.json" || {
    echo "missing checkpoint config or tokenizer" >&2
    exit 2
}
mkdir -- "$work"
python3 -B -m ace_compiler build --model "$model" --out "$work/bundle" \
    --placement shared --tensor-parallel 4 --fast-runtime
python3 -B -m ace_compiler run --bundle "$work/bundle" --engine sde --policy cross \
    --slots 2 --tokenizer "$model/tokenizer.json" --requests "$root/tests/framework/qwen7b_requests.json" \
    --out "$work/run" --prefill-threads 4 --decode-thread --prefill-slice-layers 4 --memory-gib 32
python3 -B "$root/tests/framework/qwen7b_reference.py" --bundle "$work/bundle" \
    --compare "$work/run/result.json" > "$work/reference.json"
python3 -B "$root/experiments/placement/p4_checkpoint.py" "$work" --out "$work/checkpoint.json"
