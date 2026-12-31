#!/usr/bin/env python3
"""Eight FP32 O and Down partials, plus the independent unsplit reference.

Share the hybrid reference arithmetic without modifying the archived P5
and P6.1 oracle sources whose checksums are part of their published inputs.
"""
import argparse
import json
from pathlib import Path

from oracle_hybrid import HybridReference, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--tensor-parallel", type=int, choices=(8,), required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    model = HybridReference(cfg, args.weights, 8, 8)
    result = check(model, args.actual, 1e-2)
    model.tp = model.ffn_tp = 1
    result.update(tensor_parallel=8, ffn_tensor_parallel=8,
                  unsplit_reference=check(model, args.actual, 1e-2))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
