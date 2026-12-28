"""Read-only functional check over saved dual bundles and queue outputs. No SDE or gem5 launch."""
import argparse
import json
from pathlib import Path

from ace_compiler.framework import (audit_execution, decode_output, digest, open_bundle, read, require)
from ace_compiler.graph import execution_from_result
from ace_compiler.joint import linked_pair
from ace_compiler.replay import _audit, _decode, read_arrivals
from ace_compiler.requests import read_requests
from ace_compiler.tensor_audit import verify_tensor
from transfer import verify_functional


def from_log(case, stream):
    records = {}
    for line in (case/"run.log").read_text().splitlines():
        for key in ("ACE_RUN_JSON", "ACE_PHASE_JSON"):
            if line.startswith(key+" "):
                require(key not in records, "duplicate guest summary")
                records[key] = json.loads(line[len(key)+1:])
    require(("ACE_PHASE_JSON" in records) == stream, "missing or spurious phase counters")
    return {**records["ACE_RUN_JSON"], **records.get("ACE_PHASE_JSON", {})}


def check_case(root, bundle, cfg, plan, name):
    folder = root/name
    entry = folder/"result.json"
    r, req = read(entry), read(folder/"requests.json")
    stream = name == "switch-replay"
    source = "switch_arrivals" if stream else "switch" if name == "switch-batch" else "7b_reqs"
    expected_inputs = (read_arrivals if stream else read_requests)(root/"inputs"/(source+".json"), cfg)
    require(req == expected_inputs and stream == ("stream_version" in r), "workload mismatch")
    require(r["engine"] == "sde" and r["policy"] == "cross" and r["source"] == "synthetic",
            "not a nonzero SDE execution")
    verify_tensor(bundle, entry)
    graph = execution_from_result(bundle, entry)
    case = folder/"sde-cross"
    raw = from_log(case, stream)
    layout = r["memory"]
    require(layout["slots"] == 3 and layout["decode_batch"] == 2 and layout["placement"] == "shared"
            and layout["replica_bytes"] == 0 and layout["prefill_threads"] == 8
            and layout["ffn_tensor_parallel"] == 8 and layout["tensor_parallel"] == 4,
            "wrong placement, grid or requests")
    if stream:
        tokens, events = _decode(case/"actual.bin", req, raw, layout, cfg, None)
        _audit(req, tokens, events, raw, plan, layout, 0, False, bundle=bundle)
    else:
        tokens = decode_output(case/"actual.bin", req, cfg, r["verified"], None)
    require(tokens == r["requests"] and raw == r["execution"], "saved report differs from guest outputs")
    compare = {}
    if r.get("verified"):
        reference = read(folder/"oracle.json")
        require(reference["passed"] and reference["unsplit_reference"]["passed"] and
                all(reference[k] == v for k, v in r["reference"].items()) and
                all(reference["unsplit_reference"][k] == v for k, v in r["unsplit_reference"].items()),
                "reference mismatch")
        serial = folder/"sde-serial"
        stats = from_log(serial, False)
        require(stats == read(serial/"execution.json") and
                digest(serial/"actual.bin") == r["output_sha256"], "serial control mismatch")
        audit_execution(stats, req, tokens, plan, layout, 1, bundle=bundle)
        compare = dict(split=r["reference"], unsplit=r["unsplit_reference"],
                       serial_capture_equal=True, oracle_sha256=digest(folder/"oracle.json"))
    records = []
    for epoch, decision in zip(graph["epochs"], raw["joint"], strict=True):
        window = decision["window"]
        symbols = list(epoch.get("prefill_dispatch", {}).get("projection_kernels", {}).values())
        if window["rows"]:
            require(len(symbols) == 4 and all(("_tf_" in sym) == (decision["dispatched"] == 0)
                                              for sym in symbols), "wrong function binding")
        records.append(dict(window=window, choice=epoch["joint"], functions=symbols))
    return dict(journal=records, verification=compare, tokens=[x["token_ids"] for x in tokens],
                policy=layout["joint_policy"], commands=raw["commands"], gates=raw["pim_gate_windows"],
                graph_events=raw["graph_events"], paired_steps=raw["paired_steps"],
                dispatch_checksum=raw["dispatch_checksum"], output_sha256=r["output_sha256"],
                result_sha256=digest(entry), raw_log_sha256=digest(case/"run.log"),
                requests_sha256=digest(folder/"requests.json"))


def check_cases(cases):
    for k, p in (("e0-tf", "tf"), ("e0-tfp", "tfp"), ("e0-seq", "sequential"), ("e0-budget", "joint")):
        require(cases[k]["policy"] == p and cases[k]["tokens"] == cases["e0-tf"]["tokens"]
                and cases[k]["requests_sha256"] == cases["e0-tf"]["requests_sha256"], "E0 token drift")
    budget = cases["e0-budget"]
    paired = [x for x in budget["journal"] if x["window"]["batch"]]
    require(budget["paired_steps"] == 0 and len(paired) == 2 and
            all(x["choice"]["mode"] == "serial" and x["choice"]["fallback"]
                and not x["choice"]["feasible"] and x["window"]["budget_us"] == 1 for x in paired),
            "infeasible fallback missing")
    batch, replay = cases["switch-batch"], cases["switch-replay"]
    require(batch["policy"] == replay["policy"] == "joint" and batch["verification"]["unsplit"]["passed"]
            and batch["verification"]["serial_capture_equal"] and batch["paired_steps"] == replay["paired_steps"] == 4
            and batch["journal"] == replay["journal"]
            and batch["gates"] == replay["gates"] == 1 and batch["commands"] == replay["commands"] == 107
            and batch["tokens"]+[[]] == replay["tokens"] and
            batch["dispatch_checksum"] == replay["dispatch_checksum"], "stream and batch differ")
    require([(x["choice"]["kernel"], x["choice"]["mode"]) for x in batch["journal"]] ==
            [("TFP", "serial")] + [("TFP", "immediate")]*3 + [("TF", "gated"), (None, "serial")],
            "did not execute the kernel and mode switch")


def verify(root, nz, timing):
    cfg, plan, manifest = open_bundle(nz)
    _, target, timing_manifest = open_bundle(timing)
    require(cfg["num_hidden_layers"] == 1 and manifest["source"] == "synthetic" and
            timing_manifest["timing_only"] and target["layers"] == 28 and
            manifest["ace_opt_sha256"] == timing_manifest["ace_opt_sha256"], "wrong model or compiler")
    verify_functional(timing, nz, [root/f"e0-{k}"/"result.json" for k in ("tf", "tfp")])
    cases = {name: check_case(root, nz, cfg, plan, name) for name in
             ("e0-tf", "e0-tfp", "e0-seq", "e0-budget", "switch-batch", "switch-replay")}
    check_cases(cases)
    return dict(scope="nonzero synthetic BF16, 7B body width, one layer, vocab 256, SDE functionality",
                config=cfg, ace_opt_sha256=manifest["ace_opt_sha256"],
                weights_sha256=manifest["sha256"]["weights.bin"],
                same_projection_code_in_28l_timing_bundle=True, linked=linked_pair(nz), cases=cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "nonzero", "timing"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    print(json.dumps(verify(a.root, a.nonzero, a.timing), indent=2, allow_nan=False))
