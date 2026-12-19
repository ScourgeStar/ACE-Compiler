#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || -z "$1" ]]; then
    echo 'Usage: bash experiments/calibration/onednn/run.sh NEW_DIR' >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../../../scripts/env_13950hx.sh"
d="$ACE_ONEDNN_ROOT"
lib="$d/build/src/libdnnl.a"
mkdir -p -- "$(dirname "$1")"
mkdir -- "$1"
out="$(cd "$1" && pwd)"
gcc -std=c11 -fopenmp -O2 -Wall -Wextra -Werror -I"$d/build/include" \
    -I"$d/oneDNN-3.14/include" -c "$here/matmul.c" -o "$out/matmul.o"
g++ -static -pthread -fopenmp "$out/matmul.o" "$lib" -ldl -lm -o "$out/matmul"
export ONEDNN_MAX_CPU_ISA=AVX10_2_ACE OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE
"$ACE_SDE" -future-ag -omix "$out/roi.mix" -start_ssc_mark 111 -stop_ssc_mark 222 \
    -- "$out/matmul" "$out/output.bin" | tee "$out/guest.log"
python3 -B "$here/verify.py" "$out" "$lib"
