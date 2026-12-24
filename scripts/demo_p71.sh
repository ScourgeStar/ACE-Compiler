#!/usr/bin/env bash
# Two independent synthetic requests. Persist the graph and all three arms.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/framework_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
  "") backend=(--engine sde) ;;
  --o3) backend=(--engine gem5 --num-cores 5 --private-l2 --pim-detail
                --pim-quantum-divisor 8 --pim-cacheable-io --stable-argv) ;;
  *) echo "Usage: bash scripts/demo_p71.sh [--o3]" >&2; exit 2 ;;
esac
if [[ ! -x build/ace-framework/tools/ace-opt/ace-opt ]]; then
  ACE_COMPILER_BUILD_DIR="$PWD/build/ace-framework" JOBS="${JOBS:-4}" bash scripts/build_ace_compiler.sh
fi
work=$(mktemp -d "$PWD/build/p71-demo.XXXXXXXX")
echo "Experiment directory $work"
python3 -B - "$work" <<'PY'
from pathlib import Path
import sys
from ace_compiler.framework import write
requests = [dict(id=10, arrival_ns=0, prompt=[1, 2], max_new_tokens=4),
            dict(id=20, arrival_ns=0, prompt=list(range(145)), max_new_tokens=1)]
write(Path(sys.argv[1])/"arrivals.json", requests)
PY
python3 -B -m ace_compiler build --config models/qwen-tiny-cross.json --out "$work/bundle" \
  --placement shared --fast-runtime --tail-tiles --tensor-parallel 2 --ffn-tensor-parallel 4 \
  --pim-lm-head > "$work/build.json"
for arm in serial basic aware; do
  policy=cross
  phase=--pim-phase-basic
  if [[ $arm == serial ]]; then policy=serial; fi
  if [[ $arm == aware ]]; then phase=--pim-phase-aware; fi
  python3 -B -m ace_compiler replay --bundle "$work/bundle" --requests "$work/arrivals.json" \
    --out "$work/$arm" --policy "$policy" "$phase" --prefill-threads 4 --decode-thread \
    "${backend[@]}" > "$work/$arm.log"
  python3 -B -m ace_compiler graph --bundle "$work/bundle" --result "$work/$arm/result.json" \
    --out "$work/$arm/graph.json" > "$work/$arm/graph.log"
done
python3 -B - "$work" <<'PY'
from pathlib import Path
import sys
from ace_compiler.framework import read, require
root = Path(sys.argv[1])
control = None
for arm in ("serial", "basic", "aware"):
    out = read(root/arm/"result.json")
    stats = out["execution"]
    graph = read(root/arm/"graph.json")
    outputs = [(r["id"], r["token_ids"]) for r in out["requests"]]
    payload = (outputs, stats["commands"], stats["events"], stats["decode_batches"])
    if control is None:
        control = payload
    require(payload == control, "request progression, outputs or command count changed")
    require(stats["pim_gate_windows"] == int(arm == "aware"), "unexpected gate count")
    require(stats["paired_steps"] == (0 if arm == "serial" else 3), "unexpected pairing")
    print(arm, "paired", stats["paired_steps"], "gated", stats["pim_gate_windows"],
          "wait ticks", stats["pim_gate_wait_ticks"], "tokens", outputs)
    if arm == "aware":
        for e in graph["epochs"]:
            gates = sum(w["pim_gate"] for w in e.get("dispatch_windows", []))
            print("epoch", e["epoch"], "prefill", e["prefill"], "rows", e["rows"],
                  "decode", e["decodes"], "gated windows", gates)
PY
