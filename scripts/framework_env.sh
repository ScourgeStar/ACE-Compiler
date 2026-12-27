#!/usr/bin/env bash
# Keep compiler builds and runtime tools on the same SDK and host.
framework_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$framework_root/scripts/env_hep.sh" ]] && [[ -d "/home/hlx/workspace/ACE" && ! -d "/home/scourgestar/workspace" ]]; then
    framework_host=hep
    source "$framework_root/scripts/env_hep.sh"
elif [[ -f "$framework_root/scripts/env_hpc01.sh" ]] && [[ -d "/share/hlx/ACE" && ! -d "/home/scourgestar/workspace" ]]; then
    framework_host=hpc01
    source "$framework_root/scripts/env_hpc01.sh"
else
    framework_host=13950hx
    source "$framework_root/scripts/env_13950hx.sh"
fi
export PYTHONPATH="$framework_root/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [[ -d "$framework_root/build/framework-deps" ]]; then
    export PYTHONPATH="$PYTHONPATH:$framework_root/build/framework-deps"
fi
numpy_root="$ACE_WORKSPACE/ace_multirequest_20261201/analysis-deps/root/usr/lib"
if [[ -d "$numpy_root/python3/dist-packages/numpy" ]] &&
   ! python3 -c 'import importlib.util,sys; sys.exit(importlib.util.find_spec("numpy") is None)'; then
    export PYTHONPATH="$PYTHONPATH:$numpy_root/python3/dist-packages"
    libs="$numpy_root/x86_64-linux-gnu"
    export LD_LIBRARY_PATH="$libs:$libs/blas:$libs/lapack${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
