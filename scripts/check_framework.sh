#!/usr/bin/env bash
# Build the compiler and run functional tests. Opt into gem5 with --gem5.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in ""|--offline|--gem5) ;; *) echo "Usage: bash scripts/check_framework.sh [--offline|--gem5]" >&2; exit 2 ;; esac
source scripts/framework_env.sh
if [[ "${1:-}" == --offline ]]; then
    # Load local Python dependencies but never inherit a simulator opt-in.
    unset ACE_SDE ACE_MLIR_TRANSLATE ACE_LLC ACE_LIVE_BUNDLE ACE_REPLAY_BUNDLE
    for flag in "${!ACE_TEST_@}"; do unset "$flag"; done
    python3 -c 'import numpy' || { echo "Install NumPy for the numerical reference." >&2; exit 1; }
    exec python3 -B -m unittest discover -s tests/framework -p 'test_*.py' -v
fi
export ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework"
export ACE_OPT="$ACE_COMPILER_BUILD_DIR/tools/ace-opt/ace-opt"
bash scripts/build_ace_compiler.sh
work="$(mktemp -d "$PWD/build/verify-framework.XXXXXXXX")"
echo "Verification directory $work"
gcc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -Iinclude \
    runtime/ace_queue.c tests/framework/test_queue.c -o "$work/queue"
"$work/queue"
export ACE_TEST_FRAMEWORK=1
if [[ "${1:-}" == --gem5 ]]; then
    export ACE_TEST_GEM5=1
else
    unset ACE_TEST_GEM5
fi
python3 -B -m unittest discover -s tests/framework -p 'test_*.py' -v
python3 -B tests/cross_request/test_hal.py -v
python3 -B tests/schedule/test_schedule.py -v
if [[ "${1:-}" == --gem5 ]]; then
    bash scripts/ace.sh build --config models/qwen-tiny-cross.json --out "$work/qwen"
    bash scripts/ace.sh run --bundle "$work/qwen" --requests examples/framework/tiny.json \
        --engine gem5 --verify --out "$work/smoke"
    for mode in cross serial; do
        bash scripts/ace.sh run --bundle "$work/qwen" --requests examples/framework/batch.json \
            --engine gem5 --pim-detail --verify --slots 3 --decode-batch 2 --policy "$mode" --out "$work/$mode"
    done
    bash scripts/ace.sh replay --bundle "$work/qwen" --requests examples/framework/arrivals.json \
        --engine gem5 --pim-detail --slots 3 --decode-batch 2 --out "$work/timed"
    bash scripts/ace.sh graph --bundle "$work/qwen" --result "$work/timed/result.json" \
        --out "$work/timed/graph.json"
    python3 -B - "$work" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
cross, serial = (json.loads((root / mode / "result.json").read_text()) for mode in ("cross", "serial"))
if (cross["output_sha256"] != serial["output_sha256"] or
        cross["execution"]["decode_batches"] != serial["execution"]["decode_batches"] or
        cross["execution"]["peak_decode_batch"] != 2 or
        cross["execution"]["paired_in_flight_ticks"] <= 0 or
        serial["execution"]["paired_in_flight_ticks"] != 0):
    raise SystemExit("gem5 cross-request batch or in-flight interval mismatch")
print("PASS gem5 paired and serial execution")
timed = json.loads((root / "timed/result.json").read_text())
graph = json.loads((root / "timed/graph.json").read_text())
if graph["count"] != 500 or len(graph["slot_reuse"]) != 1:
    raise SystemExit("gem5 replay graph or slot reuse mismatch")
if (timed["metrics"]["cancelled"] != 1 or timed["metrics"]["admitted"] != 4 or
        [r["token_ids"] for r in timed["requests"] if r["token_ids"]] !=
        [r["token_ids"] for r in cross["requests"]]):
    raise SystemExit("gem5 replay mismatch")
counts = dict(pimDetailedCommands=180, pimRankJobs=384, pimBankTouches=1224,
              pimReductionAdds=2488, pimKvPublications=20, pimKvVisibleBytes=7168)
for report in (cross, serial, timed):
    if any(report["device"]["detail_counters"][k] != v for k, v in counts.items()):
        raise SystemExit("gem5 detailed PIM counters disagree with the Qwen-Tiny fixture")
print("PASS gem5 replay and detailed PIM counters")
PY
    python3 -B tests/framework/check_pim_window.py
    python3 -B tests/framework/check_pim_detail.py
fi
