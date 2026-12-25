#!/usr/bin/env bash
# From a prepared HEP worktree run: bash scripts/submit_p86.sh [--dry-run]
# Stage jobs get the absolute worktree as --chdir, since Slurm spools the script.
set -eo pipefail
if [[ ${1:-} == --stage ]]; then
    stage=$2
    out=$3
    [[ $(git rev-parse HEAD) == "$4" ]] || { echo "checkout moved" >&2; exit 1; }
    source scripts/framework_env.sh
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    modes=(base n0 single)
    bench=experiments/placement
    echo "$(date -Is) $SLURMD_NODENAME $SLURM_JOB_ID $stage $4"
    case "$stage" in
        build)
            python3 -B "$bench/p86_m16.py" "$out/layer" "${modes[$SLURM_ARRAY_TASK_ID]}" --build-only ;;
        predict)
            python3 -B "$bench/p86_transfer.py" "$out/layer" "$out/predictions.json"
            (cd "$out" && sha256sum predictions.json > predictions.sha256 && cat predictions.sha256) ;;
        capture)
            python3 -B "$bench/p86_m16.py" "$out/layer" "${modes[$SLURM_ARRAY_TASK_ID]}" --capture-only ;;
        gate)
            python3 -B experiments/calibration/p86_gate.py "$out/layer" "$out/gate" --o3 --timeout 1200 ;;
        score)
            (cd "$out" && sha256sum -c predictions.sha256)
            python3 -B "$bench/p86_transfer.py" "$out/layer" "$out/result.json" \
                --compare "$out/predictions.json" "$out/gate/result.json" ;;
        *) exit 2 ;;
    esac
    exit 0
fi

set -u
cd "$(dirname "$0")/.."
rev=$(git rev-parse HEAD)
if [[ $# == 1 && $1 == --dry-run ]]; then
    out="$PWD/build/p86.dry"
elif [[ $# == 0 ]]; then
    command -v sbatch >/dev/null
    [[ -x build/ace-framework/tools/ace-opt/ace-opt ]] || {
        echo "Build ace-opt in this worktree first" >&2
        exit 1
    }
    out=$(mktemp -d "$PWD/build/p86.XXXXXXXX")
else
    echo "usage: bash scripts/submit_p86.sh [--dry-run]" >&2
    exit 2
fi
echo "P86 $rev -> $out"
submit_stage() {
    local name=$1 time=$2 response
    shift 2
    local -a args=(--parsable --partition=hepnodes --chdir="$PWD" --mem=4G --cpus-per-task=1
                   --hint=nomultithread --time="$time" --job-name="p86-$name"
                   --output="$out/$name-%A-%a.log" "$@" scripts/submit_p86.sh --stage "$name" "$out" "$rev")
    if [[ $out == "$PWD/build/p86.dry" ]]; then
        printf 'sbatch ' >&2
        printf '%q ' "${args[@]}" >&2
        printf '\n' >&2
        echo "$name"
        return
    fi
    response=$(sbatch "${args[@]}") || return 1
    echo "$name $response" >&2
    echo "${response%%;*}"
}
build_id=$(submit_stage build 15 --array=0-2)
predict_id=$(submit_stage predict 5 --dependency="afterok:$build_id")
capture_id=$(submit_stage capture 120 --array=0-2 --dependency="afterok:$predict_id")
gate_id=$(submit_stage gate 50 --dependency="afterok:$predict_id")
submit_stage score 5 --dependency="afterok:$capture_id:$gate_id"
