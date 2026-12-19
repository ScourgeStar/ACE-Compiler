#!/usr/bin/env bash
# Reproduce the full-model host check and optionally probe layer 0 under SDE.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/check_qwen7b.sh MODEL OUT [--sde-kernels]

MODEL is the local Qwen/Qwen2.5-7B base checkpoint with tokenizer.json.
OUT must be a new directory with space for a 15.2 GB BF16 export.
Build OUT/model, run both host policies with NumPy verification in OUT/host,
and compare greedy tokens with the saved Transformers reference in OUT/reference.json.
--sde-kernels also checks seven independent layer 0 projections under SDE
and writes OUT/seven_kernels.json.
EOF
}

if [[ $# == 1 && ( $1 == --help || $1 == -h ) ]]; then
    usage
    exit 0
fi
if [[ ( $# != 2 && $# != 3 ) || ( $# == 3 && $3 != --sde-kernels ) ||
      -z $1 || -z $2 || $1 == -* || $2 == -* ]]; then
    usage >&2
    exit 2
fi

model=$1
out=$2
if [[ ! -f "$model/config.json" || ! -f "$model/tokenizer.json" ]]; then
    echo "Expected config.json and tokenizer.json in $model" >&2
    exit 2
fi
if [[ -e "$out" || -L "$out" ]]; then
    echo "Output already exists: $out" >&2
    exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/scripts/framework_env.sh"
tests="$root/tests/framework"
if [[ ! -f "$tests/qwen7b_reference.json" ]]; then
    echo "Missing saved Transformers reference: $tests/qwen7b_reference.json" >&2
    exit 1
fi
if [[ $# == 3 && ! -x "$ACE_SDE" ]]; then
    echo "Missing Intel SDE executable: $ACE_SDE" >&2
    exit 1
fi
python3 -B -c 'import numpy, tokenizers'
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
echo "Verification directory $out"
python3 -m ace_compiler build --model "$model" --out "$out/model"
python3 -m ace_compiler run --bundle "$out/model" --engine host --verify \
    --policy cross --slots 2 --tokenizer "$model/tokenizer.json" \
    --requests "$tests/qwen7b_requests.json" --out "$out/host"
python3 -B "$tests/qwen7b_reference.py" --bundle "$out/model" \
    --compare "$out/host/result.json" > "$out/reference.json"
echo "PASS Qwen2.5-7B host, NumPy and Transformers token checks"
if [[ $# == 3 ]]; then
    python3 -B "$tests/check_seven_kernels.py" --bundle "$out/model" \
        --layer 0 > "$out/seven_kernels.json"
    echo "PASS Qwen2.5-7B layer 0 SDE projection checks"
fi
