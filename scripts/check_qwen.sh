#!/usr/bin/env bash
# Compare fresh or saved ACE runs with the original local Hugging Face model.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 && ( $# != 4 || "$2" != "--compare-existing" ) ]]; then
    echo "Usage: bash scripts/check_qwen.sh MODEL [--compare-existing CHAT_RUN BATCH_RUN]" >&2
    exit 2
fi
model="$(realpath "$1")"
reference_env="${ACE_HF_PYTHONPATH:-${PYTHONPATH:-}}"
PYTHONPATH="$reference_env" python3 -B -c "import torch, tokenizers; from transformers import Qwen2ForCausalLM"
work="$(mktemp -d "$PWD/build/verify-qwen.XXXXXXXX")"
echo "Verification directory $work"
if [[ $# == 1 ]]; then
    chat="$work/chat"
    batch="$work/batch"
    bash scripts/ace.sh build --model "$model" --out "$work/model"
    common=(--bundle "$work/model" --tokenizer "$model/tokenizer.json" --decode-batch 2 --verify)
    bash scripts/ace.sh run "${common[@]}" --slots 2 --requests examples/framework/qwen_prompts.json --out "$chat"
    bash scripts/ace.sh run "${common[@]}" --slots 3 --requests examples/framework/qwen_batch.json --out "$batch"
else
    chat="$3"
    batch="$4"
fi
python3 -B - "$chat" "$batch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

runs = []
for name in sys.argv[1:]:
    root = Path(name)
    report = json.loads((root / "result.json").read_text())
    oracle = json.loads((root / "oracle.json").read_text())
    if not (report["verified"] and report["policy"] == "cross" and oracle["passed"]
            and oracle["atol"] <= 0.01 and report["execution"]["paired_steps"] > 0):
        raise SystemExit(f"Failed cross-request verification in {root}")
    for mode in ("cross", "serial"):
        with (root / f"sde-{mode}/actual.bin").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != report["output_sha256"]:
                raise SystemExit(f"Changed SDE output in {root}")
    runs.append(report)
if runs[0]["bundle_sha256"] != runs[1]["bundle_sha256"]:
    raise SystemExit("Expected both request streams to reuse one model")
g = runs[1]["execution"]
if not any(e[1] and len(ids) == 2 for e, ids in zip(g["events"], g["decode_batches"], strict=True)):
    raise SystemExit("Missing a joint epoch with two independent decoders")
PY
for name in prompts batch; do
    target="$chat"
    if [[ "$name" == batch ]]; then target="$batch"; fi
    for dtype in float32 bfloat16; do
        PYTHONPATH="$reference_env" python3 -B tests/framework/qwen_reference.py --model "$model" \
            --requests "examples/framework/qwen_$name.json" --compare "$target/result.json" \
            --dtype "$dtype" > "$work/$name-$dtype.json"
        echo "PASS Transformers $name $dtype"
    done
done
