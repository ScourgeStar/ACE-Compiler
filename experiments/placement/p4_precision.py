"""Audit paired TP1/TP4 replay tokens against independent NumPy reductions.

Logit/KV drift compares the two NumPy references only while their inputs are
identical. A replay contains greedy tokens, not captured logits or KV planes.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
import numpy as np
from framework.oracle import Reference
from ace_compiler.framework import digest, open_bundle, read, require, write
from ace_compiler.replay import _decode


def compare(req, one, four):
    p = np.array(req["prompt"], dtype=np.uint32)
    n = req["max_new_tokens"]
    a, x, u = one.forward(p, n)
    b, y, v = four.forward(p, n)
    diffs = np.flatnonzero(a != b)
    until = int(diffs[0])+1 if len(diffs) else n
    valid = len(p) + until - 1
    return (a.tolist(), b.tolist(),
            dict(id=req["id"], generated=n, first_different_token=until if len(diffs) else None,
                 common_input_steps=until, kv_rows=valid,
                 max_abs_logits=float(np.max(np.abs(x[:until]-y[:until]))),
                 max_abs_kv=float(np.max(np.abs(u[:, :, :valid]-v[:, :, :valid])))))


def audit(root):
    bundles = {tp: root / f"bundle_shared_t{tp}" for tp in (1, 4)}
    first, _, m1 = open_bundle(bundles[1])
    second, _, m4 = open_bundle(bundles[4])
    require(first == second and m1["sha256"]["weights.bin"] == m4["sha256"]["weights.bin"]
            and m1.get("tensor_parallel", 1) == 1 and m4["tensor_parallel"] == 4
            and not m1.get("timing_only") and not m4.get("timing_only"), "different models or weights")
    variants = {"4x1_k0_crs": 1, "1x4_k0_crs": 4, "1x4_k2_ser": 4, "1x4_k2_adp": 4}
    refs = [Reference(first, bundles[t]/"weights.bin", t) for t in (1, 4)]
    windows = {}
    totals = {name: 0 for name in variants}
    requests = diverged = 0
    for kind in ("code", "conv"):
        for i in range(3):
            win = f"{kind}_w{i}"
            inputs, measured, hashes = None, {}, {}
            for name, tp in variants.items():
                case = root / "runs" / f"{win}_{name}"
                result = read(case/"result.json")
                tokens = case / ("gem5-"+result["policy"]) / "actual.bin"
                require(result["engine"] == "gem5" and result["memory"].get("tensor_parallel", 1) == tp
                        and result["policy"] == {"crs": "cross", "ser": "serial", "adp": "adaptive"}[name[-3:]]
                        and digest(bundles[tp]/"manifest.json") == result["bundle_sha256"]
                        and digest(case/"requests.json") == result["requests_sha256"]
                        and digest(tokens) == result["output_sha256"], "replay or bundle mismatch")
                req = read(case/"requests.json")
                require(req and (inputs is None or req == inputs), "unpaired request set")
                inputs = req
                observed, _ = _decode(tokens, req, result["execution"], result["memory"], first, None)
                require(all(r["finish_reason"] == "length" for r in observed),
                        "this audit requires full generation without EOS or cancellations")
                measured[name] = [r["token_ids"] for r in observed]
                hashes[name] = digest(tokens)
            stats = []
            for j, req in enumerate(inputs):
                a, b, record = compare(req, *refs)
                stats.append(record)
                requests += 1
                diverged += a != b
                for name, tp in variants.items():
                    totals[name] += measured[name][j] == (a if tp == 1 else b)
            windows[win] = dict(requests_sha256=result["requests_sha256"], outputs_sha256=hashes,
                                reference_comparison=stats)
    return dict(source="P4 8L scaled Azure replay with synthetic BF16 weights",
                weights_sha256=m1["sha256"]["weights.bin"], requests=requests, variants=variants,
                matched_own_reference=totals, different_reference_sequences=diverged,
                passed=all(good == requests for good in totals.values()), windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output already exists")
    report = audit(args.root)
    write(args.out, report)
    print({k: v for k, v in report.items() if k != "windows"})
    sys.exit(0 if report["passed"] else 1)
