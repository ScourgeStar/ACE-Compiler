#!/usr/bin/env bash
# Local host defaults. No downloads or changes to the system environment.
framework_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$framework_root/scripts/env_13950hx.sh"
export PYTHONPATH="$framework_root/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -d "$framework_root/build/framework-deps" ]]; then
    export PYTHONPATH="$PYTHONPATH:$framework_root/build/framework-deps"
fi
# NumPy is needed by --verify only. Use the lab's unpacked package if the
# active interpreter has no installed NumPy.
numpy_root="$ACE_WORKSPACE/ace_multirequest_20261201/analysis-deps/root/usr/lib"
if [[ -d "$numpy_root/python3/dist-packages/numpy" ]] &&
   ! python3 -c 'import importlib.util,sys; sys.exit(importlib.util.find_spec("numpy") is None)'; then
    export PYTHONPATH="$PYTHONPATH:$numpy_root/python3/dist-packages"
    libs="$numpy_root/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$libs:$libs/blas:$libs/lapack${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
