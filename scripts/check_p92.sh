#!/usr/bin/env bash
# Never starts gem5. The O3 experiment has its own mandatory freeze step.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$# ${1:---offline}" in
    "0 --offline"|"1 --offline")
        unset ACE_LLC ACE_MLIR_TRANSLATE
        export PYTHONPATH="$PWD/tests/framework:$PYTHONPATH"
        python3 -B -m unittest -v test_p92_joint.Arguments test_p92_joint.HostPolicy
        python3 -B experiments/p92/test_diagnose.py -v
        exec python3 -B experiments/p92/verify_results.py
        ;;
    "2 --raw")
        exec python3 -B experiments/p92/verify_results.py --raw "$2"
        ;;
    "2 --sde") ;;
    *) echo "Usage: bash scripts/check_p92.sh [--offline | --raw EXTRACTED_ARCHIVE | --sde NEW_DIR]" >&2; exit 2 ;;
esac

r="$2"
mkdir -p -- "$(dirname -- "$r")"
mkdir -- "$r"
source scripts/framework_env.sh
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
export ACE_OPT="$ACE_COMPILER_BUILD_DIR/tools/ace-opt/ace-opt"
bash scripts/build_ace_compiler.sh
python3 -B experiments/p92/inputs.py "$r/inputs"
ace=(python3 -B -m ace_compiler)
build=(build --fast-runtime --placement shared --tensor-parallel 4 --ffn-tensor-parallel 8 --joint-prefill)
"${ace[@]}" "${build[@]}" --config models/qwen2.5-7b.json --timing-only --out "$r/t02"
"${ace[@]}" "${build[@]}" --config "$r/inputs/7b_1l.json" --out "$r/nz01"

invoke=(--engine sde --bundle "$r/nz01" --prefill-threads 8 --decode-thread --slots 3 --decode-batch 2)
e0=(run "${invoke[@]}" --requests "$r/inputs/7b_reqs.json")
for variant in tf tfp; do
    "${ace[@]}" "${e0[@]}" --joint-policy "$variant" --verify --out "$r/e0-$variant" > "$r/e0-$variant.json"
done
"${ace[@]}" "${e0[@]}" --joint-policy sequential --out "$r/e0-seq" > "$r/e0-seq.json"
"${ace[@]}" "${e0[@]}" --joint-policy joint --decode-budget-us 1 --out "$r/e0-budget" > "$r/e0-budget.json"
"${ace[@]}" run "${invoke[@]}" --requests "$r/inputs/switch.json" --joint-policy joint --verify \
    --out "$r/switch-batch" > "$r/switch-batch.json"
"${ace[@]}" replay "${invoke[@]}" --requests "$r/inputs/switch_arrivals.json" --joint-policy joint \
    --out "$r/switch-replay" > "$r/switch-replay.json"
python3 -B experiments/p92/verify_stage1.py "$r" "$r/nz01" "$r/t02" > "$r/7b_nonzero_correctness.json"
"${ace[@]}" joint-plan --bundle "$r/t02" --rows 13 --pos 64 --prefill-layers 4 --decode-layers 28 \
    --kv-before 1024 1536 > "$r/explain.json"
probe=(python3 -B tests/framework/check_tensor_objects.py --bundle "$r/t02" --out "$r/objects")
"${probe[@]}" > "$r/objects.json"
"${probe[@]}" --audit | cmp - "$r/objects.json"
echo "Validated P92 functional records in $r"
