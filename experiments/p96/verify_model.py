#!/usr/bin/env python3
"""Exercise the same model entry point with nonzero synthetic weights.

The small two-layer model spans every M bucket and a chunk boundary. The other
fixture preserves the Qwen-7B projection dimensions for one layer only. Both
check serial/cross equality. Only the small fixture supports optional O3 here.
"""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests/framework")]

from ace_compiler.framework import build, digest, read, require, run, write
from ace_compiler.p94_coopt import DEFAULT_OPT, QWEN7B_CFG
from ace_compiler.tensor_audit import verify_tensor


def fixture(layer):
    cfg = dict(QWEN7B_CFG, model_type="qwen2", vocab_size=128)
    if layer:
        cfg.update(num_hidden_layers=1, max_position_embeddings=2048)
        requests = [dict(id=1, prompt=[2, 3, 10, 7, 1], max_new_tokens=2),
                    dict(id=2, prompt=list(range(13)), max_new_tokens=1)]
    else:
        cfg.update(model_name="tiny-qwen", hidden_size=512, intermediate_size=4096,
                   num_attention_heads=8, head_dim=64, num_hidden_layers=2, max_position_embeddings=256)
        requests = [dict(id=i, prompt=[(j*5+i) % 127 for j in range(m)], max_new_tokens=t)
                    for i, m, t in ((1, 5, 3), (2, 23, 2), (3, 67, 2))]
    return cfg, requests


def exercise(folder, opt, simulator, layer):
    folder.mkdir(parents=True)
    cfg, rows = fixture(layer)
    write(folder / "config.json", cfg)
    write(folder / "requests.json", rows)
    bundle = folder / "bundle"
    build(folder / "config.json", None, bundle, opt, placement="shared", fast_runtime=True, tensor_parallel=8)
    for case, telemetry in (("idle", "0"), ("forced", "0x01FF0000000000FF")):
        if case == "idle" and layer:
            continue
        with patch.dict(os.environ, ACE_TEST_RANK_TELEMETRY=telemetry):
            run(bundle, folder / "requests.json", folder / case, verify=True, engine="sde",
                decode_batch=1 if layer else 2)
    if simulator:
        write(folder / "sim_requests.json", [dict(r, max_new_tokens=2) for r in rows[:2]])
        with patch.dict(os.environ):
            os.environ.pop("ACE_TEST_RANK_TELEMETRY", None)
            run(bundle, folder / "sim_requests.json", folder / "sim", simulator=simulator,
                engine="gem5", verify=True, decode_batch=2)


def reductions(bundle, actual, *, discrepancies=None):
    """Compare the two independent FP32 reduction orders at every differing KV element."""
    import numpy as np
    from oracle_hybrid import HybridReference
    from cross_request.oracle import Reader

    ref = HybridReference(read(bundle / "config.json"), bundle / "weights.bin", 8, 8)
    reader = Reader(actual)
    summary = []
    while reader.pos < len(reader.data):
        rid, n, g, t = map(int, reader.read("<u4", 4))
        prompt, tokens = reader.read("<u4", n), reader.read("<u4", g)
        logits = reader.read("<f4", g, ref.vocab)
        kv = reader.bf(ref.depth, 2, t, ref.kv)
        ref.tp = ref.ffn_tp = 8
        ta, la, a = ref.forward(prompt, g)
        ref.tp = ref.ffn_tp = 1
        tb, lb, b = ref.forward(prompt, g)
        require(np.isfinite(logits).all() and np.isfinite(kv).all() and
                np.array_equal(tokens, ta) and np.array_equal(tokens, logits.argmax(axis=1)) and
                np.max(abs(kv-a)) <= 0.01 and np.max(abs(logits-la)) <= 0.01,
                f"Request {rid} failed the eight-shard numerical check")
        outside = abs(kv-b) > 0.01
        if discrepancies is not None:
            # These are BF16 numbers widened to FP32 by the capture reader and the reference.
            # Give negative and positive encodings a common increasing order around zero.
            def code(x):
                bits = int(np.float32(x).view(np.uint32)) >> 16
                return -(bits & 0x7fff) if bits & 0x8000 else bits
            for index in zip(*np.where(outside)):
                depth, kind, pos, col = map(int, index)
                discrepancies.append(dict(request_id=rid, layer=depth, tensor=("K", "V")[kind],
                                          position=pos, column=col, actual=float(kv[index]),
                                          tp8=float(a[index]), unsharded=float(b[index]),
                                          bf16_steps=abs(code(kv[index]) - code(b[index]))))
        summary.append(dict(request_id=rid, prompt_rows=n, kv_elements=int(kv.size),
                            tokens_match_both=bool(np.array_equal(ta, tb)),
                            tp8_max_abs_logits=float(np.max(abs(logits-la))),
                            tp8_max_abs_kv=float(np.max(abs(kv-a))),
                            unsplit_max_abs_logits=float(np.max(abs(logits-lb))),
                            unsplit_max_abs_kv=float(np.max(abs(kv-b))),
                            references_max_abs_kv=float(np.max(abs(a-b))),
                            outside_unsplit_atol=int(outside.sum()),
                            outside_equal_to_tp8=int((outside & (kv == a)).sum())))
    return summary


def inspect(folder, frozen, *, layer=False, simulate=False, recheck=False, discrepancies=None):
    bundle = folder / "bundle"
    cfg, rows = fixture(layer)
    require(read(folder / "config.json") == cfg and read(folder / "requests.json") == rows,
            "Model or requests changed")
    result = dict(synthetic_weights=True, hidden_size=cfg["hidden_size"], layers=cfg["num_hidden_layers"],
                  ffn_size=cfg["intermediate_size"], vocab_size=cfg["vocab_size"],
                  manifest_sha256=digest(bundle / "manifest.json"))
    if layer:
        for m in (16, 32, 64):
            name = f"tensor_m{m}.o"
            require(digest(bundle / name) == digest(frozen / name), f"M{m} differs from the timing kernel")
        result["kernel_objects_match_frozen"] = True
    cases = ["forced"] if layer else ["idle", "forced"]
    if simulate:
        cases.append("sim")
    for name in cases:
        path = folder / name
        report = read(path / "result.json")
        check = verify_tensor(bundle, path / "result.json")["execution"]
        engine, execution = report["engine"], report["execution"]
        reference = read(path / "oracle.json")
        actual = path / f"{engine}-cross/actual.bin"
        require(report["verified"] and reference["passed"] and report["source"] == "synthetic" and
                engine == ("gem5" if name == "sim" else "sde") and execution["paired_steps"] > 0 and
                digest(actual) == digest(path / "sde-cross/actual.bin") == digest(path / "sde-serial/actual.bin"),
                f"{name} serial and concurrent captures differ or have no overlap opportunity")
        splits = sum(x["split"] for x in execution["tp8_buckets"])
        if name == "idle":
            require(splits == execution["tp8_stolen"] == 0, "Unexpected idle transfer")
        elif name == "forced":
            require(splits == execution["prefill_layers"] and
                    execution["tp8_stolen"] >= splits * (5 if layer else 8), "Missing forced transfer")
        else:
            require(check["counters_checked"] and check["paired_in_flight_ticks"] > 0,
                    "Expected observed ACE and DIMM-PIM overlap")
        row = dict(engine=engine, actual_sha256=digest(actual), reference=report["reference"],
                   unsplit_reference=report["unsplit_reference"], split_layers=splits,
                   transfers=execution["tp8_stolen"], physical_tickets=execution["commands"],
                   counters_checked=check["counters_checked"], graph_events=check["graph_events"],
                   **check["expected_prefill"]["totals"])
        if name == "sim":
            row.update(paired_in_flight_ticks=check["paired_in_flight_ticks"],
                       observed_per_core=check["observed_per_core"],
                       simulator_sha256=report["simulator_sha256"], stats_sha256=check["stats_sha256"])
        if recheck and name != "idle":
            witness = discrepancies.setdefault(engine, []) if discrepancies is not None else None
            row["reductions"] = reductions(bundle, actual, discrepancies=witness)
        result[name] = row
    if not layer:
        require(result["idle"]["actual_sha256"] == result["forced"]["actual_sha256"],
                "The same model changed outputs with FFN decomposition")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Run in a fresh directory")
    action.add_argument("--inspect", type=Path, help="Read back the same evidence")
    parser.add_argument("--ace-opt", type=Path, default=DEFAULT_OPT)
    parser.add_argument("--simulator", type=Path, help="Also run the two-layer fixture under gem5")
    parser.add_argument("--qwen-layer", type=Path, metavar="BUNDLE_FROZEN",
                        help="One full-width Qwen layer, compare objects with this frozen bundle")
    args = parser.parse_args()
    if args.simulator and (args.qwen_layer or args.inspect):
        parser.error("--simulator requires the two-layer --out fixture")
    folder = (args.out or args.inspect).resolve()
    layer = args.qwen_layer is not None
    if args.out:
        exercise(folder, args.ace_opt.resolve(), args.simulator, layer)
    path = folder / "verification.json"
    simulate = bool(args.simulator) if args.out else "sim" in read(path)
    data = inspect(folder, args.qwen_layer, layer=layer, simulate=simulate, recheck=True)
    if args.out:
        write(path, data)
    else:
        require(read(path) == data, "Saved numerical receipt differs from archived captures")
    print(f"Verified {data['layers']} layer(s) with nonzero weights, results in {path}")


if __name__ == "__main__":
    main()
