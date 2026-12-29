#!/usr/bin/env bash
# Run from an ACE-Compiler checkout with the P93 simulator and T02 bundle.
# First argument is a fresh scratch directory. Input tarball is never modified.
set -eo pipefail
if [ "$#" -ne 3 ]; then
    echo "usage: bash replay.sh NEW_DIR LIBXSMM_TAR_GZ P93_EVAL_RUNS" >&2
    exit 2
fi
scratch=$(realpath -m "$1")
archive=$(realpath "$2")
reference=$(realpath "$3")
hr=$(cd "$(dirname "$0")" && pwd)
cd "$hr"/../..
source scripts/framework_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
test -f "$archive"
test -d "$reference"
mkdir "$scratch"
mkdir "$scratch/libxsmm"
cp "$archive" "$scratch/libxsmm.tar.gz"
(
    cd "$scratch"
    echo "2f5ab8da2e14151c3ccf66adcd086f7c845fbb9e95b588fb978a0dce3cc5640a  libxsmm.tar.gz" | sha256sum -c
    tar -xzf libxsmm.tar.gz -C libxsmm --strip-components=1
    cd libxsmm
    make -j8 STATIC=1 BLAS=0 FORTRAN=0 CC=gcc CXX=g++ lib > ../libbuild.log 2>&1
    gcc -O2 -Iinclude src/libxsmm_binaryexport_generator.c lib/libxsmm.a -lm -ldl -lpthread -o ../export
)
python3 -B "$hr/build.py" "$scratch" verify --small 16
python3 -B "$hr/build.py" "$scratch" host --small 16
(
    cd "$scratch/xsmm16"
    "$ACE_SDE" -future-ag -- ./host-sde host08x 32 2 1536 128 8 1 fused 1 15032385536 52500 24 4 28 1024,1536 \
        2>&1 | tee host-sde.log
)
python3 -B "$hr/run.py" "$scratch"
python3 -B "$hr/check_links.py" "$scratch/xsmm16" > "$scratch/links.json"
python3 -B "$hr/verify.py" "$reference" --host "$scratch/xsmm16/w3b" > "$scratch/comparison.json"
echo "Verified report at $scratch/comparison.json"
