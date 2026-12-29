#!/usr/bin/env bash
# Offline unit verification or full Intel SDE non-zero 7B functional verification for P93 (2A+2B).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

case "$# ${1:---offline}" in
    "0 --offline"|"1 --offline")
        unset ACE_LLC ACE_MLIR_TRANSLATE
        export PYTHONPATH="$PWD/tests/framework:$PYTHONPATH"
        python3 -B -m unittest -v test_p93_corun_joint
        python3 -B experiments/p93/verify_p93_results.py
        exec bash scripts/check_p92.sh --offline
        ;;
    "2 --sde") ;;
    *) echo "Usage: bash scripts/check_p93.sh [--offline | --sde NEW_DIR]" >&2; exit 2 ;;
esac

r="$2"
mkdir -p -- "$(dirname -- "$r")"
mkdir -- "$r"
source scripts/framework_env.sh
if [[ -z "${ACE_OPT:-}" ]]; then
    if [[ -x "$PWD/build/ace-framework/tools/ace-opt/ace-opt" ]]; then
        export ACE_OPT="$PWD/build/ace-framework/tools/ace-opt/ace-opt"
    elif [[ -x "$PWD/../ACE-Compiler-p92-codex/build/ace-framework/tools/ace-opt/ace-opt" ]]; then
        export ACE_OPT="$PWD/../ACE-Compiler-p92-codex/build/ace-framework/tools/ace-opt/ace-opt"
    else
        export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
        export ACE_OPT="$ACE_COMPILER_BUILD_DIR/tools/ace-opt/ace-opt"
        bash scripts/build_ace_compiler.sh
    fi
fi

python3 -B experiments/p92/inputs.py "$r/inputs"
ace=(python3 -B -m ace_compiler --)
ace=(python3 -B -m ace_compiler)
build_cmd=(build --fast-runtime --placement shared --tensor-parallel 4 --ffn-tensor-parallel 8 --joint-corun --ace-opt "$ACE_OPT")
"${ace[@]}" "${build_cmd[@]}" --config models/qwen2.5-7b.json --timing-only --out "$r/t02"
"${ace[@]}" "${build_cmd[@]}" --config "$r/inputs/7b_1l.json" --out "$r/nz01"

invoke=(--engine sde --bundle "$r/nz01" --prefill-threads 8 --decode-thread --slots 3 --decode-batch 2)
e0=(run "${invoke[@]}" --requests "$r/inputs/7b_reqs.json")
for variant in corun4 solo8; do
    "${ace[@]}" "${e0[@]}" --corun-policy "$variant" --verify --out "$r/e0-$variant" > "$r/e0-$variant.json"
done
"${ace[@]}" "${e0[@]}" --corun-policy sequential --verify --out "$r/e0-seq" > "$r/e0-seq.json"
"${ace[@]}" "${e0[@]}" --corun-policy joint_2a --out "$r/e0-2a" > "$r/e0-2a.json"
"${ace[@]}" "${e0[@]}" --corun-policy joint_2b --out "$r/e0-2b" > "$r/e0-2b.json"
"${ace[@]}" "${e0[@]}" --corun-policy joint --decode-budget-us 1 --out "$r/e0-budget" > "$r/e0-budget.json"
"${ace[@]}" run "${invoke[@]}" --requests "$r/inputs/switch.json" --corun-policy joint --verify \
    --out "$r/switch-batch" > "$r/switch-batch.json"
"${ace[@]}" replay "${invoke[@]}" --requests "$r/inputs/switch_arrivals.json" --corun-policy joint \
    --out "$r/switch-replay" > "$r/switch-replay.json"

"${ace[@]}" corun-plan --bundle "$r/t02" --rows 13 --pos 64 --prefill-layers 4 --decode-layers 28 \
    --kv-before 1024 1536 --decode-budget-us 50000 > "$r/explain_50ms.json"
"${ace[@]}" corun-plan --bundle "$r/t02" --rows 13 --pos 64 --prefill-layers 4 --decode-layers 28 \
    --kv-before 1024 1536 --decode-budget-us 0 > "$r/explain_0ms.json"
"${ace[@]}" verify-tensor --bundle "$r/nz01" --result "$r/switch-replay/result.json" > "$r/verify_replay.json"
"${ace[@]}" graph --bundle "$r/nz01" --result "$r/switch-replay/result.json" --out "$r/switch-graph.json"

probe=(python3 -B tests/framework/check_tensor_objects.py --bundle "$r/t02" --out "$r/objects")
"${probe[@]}" > "$r/objects.json"
"${probe[@]}" --audit | cmp - "$r/objects.json"
echo "Validated P93 2A+2B functional records in $r"
