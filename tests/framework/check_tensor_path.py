"""Run or re-audit one nonzero GQA example with a two-lane Decode batch."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.framework import (audit_execution, build, decode_output, digest, open_bundle,
                                    read, require, run, write)
from ace_compiler.graph import execution_from_result
from ace_compiler.requests import normalize_requests
from ace_compiler.tensor_audit import verify_execution
from ace_compiler.tensor_link import verify_linked_projections
from ace_compiler.weights import normalize_config


def example():
    cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
    cfg.update(model_name="GQA-TP4-FFN8", hidden_size=256, num_attention_heads=8,
               intermediate_size=512, tie_word_embeddings=False)
    requests = [dict(id=j+1, prompt=[(9*i+3*j+1) % 64 for i in range(length)], arrival_epoch=0,
                     max_new_tokens=count) for j, (length, count) in enumerate(((4, 5), (6, 4), (17, 2)))]
    return cfg, requests


def generate(root, gem5):
    root.mkdir(parents=True, exist_ok=False)
    cfg, requests = example()
    write(root / "cfg.json", cfg)
    write(root / "reqs.json", requests)
    build(root / "cfg.json", None, root / "bundle", placement="shared", fast_runtime=True,
          tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8, tensor_auto_plan=True,
          tensor_align_apack=True, tensor_l2_bytes=1048576)
    options = dict(engine="sde")
    if gem5:
        options = dict(engine="gem5", stable_argv=True, private_l2=True, num_cores=9,
                       pim_detail=True, pim_cacheable_io=True, pim_quantum_divisor=8)
    out = root / ("o3" if gem5 else "sde")
    run(root / "bundle", root / "reqs.json", out, verify=True, slots=3, decode_batch=2,
        prefill_threads=8, decode_thread=True, prefill_slice_layers=2, policy="cross", **options)
    write(out / "graph.json", execution_from_result(root / "bundle", out / "result.json"))


def audit(root, gem5, *, recompute=False):
    """Recheck raw outputs, the serial control, graph and optional simulator counters."""
    bundle = root / "bundle"
    out = root / ("o3" if gem5 else "sde")
    cfg, plan, manifest = open_bundle(bundle)
    example_cfg, requests = example()
    require(read(root / "cfg.json") == example_cfg and read(root / "reqs.json") == requests
            and cfg == normalize_config(example_cfg)
            and read(out / "requests.json") == normalize_requests(requests, cfg),
            "wrong tensor smoke inputs")
    require(manifest["source"] == "synthetic" and plan["tensor_lowering"]["apack_alignment_bytes"] == 64
            and plan["tensor_auto_plan"]["l2_bytes"] == 1048576, "wrong tensor smoke bundle")
    report = read(out / "result.json")
    verified = verify_execution(bundle, cfg, plan, out / "result.json")
    g = execution_from_result(bundle, out / "result.json")
    if (out / "graph.json").is_file():
        require(read(out / "graph.json") == g, "stored execution graph changed")
    checks = ["sde-cross", "sde-serial"] + (["gem5-cross"] if gem5 else [])
    require(report["checks"] == checks and report["verified"] and report["policy"] == "cross"
            and report["engine"] == ("gem5" if gem5 else "sde"), "wrong verification backends")
    ref = read(out / "oracle.json")
    require(all(ref[k] == v for k, v in report["reference"].items())
            and all(ref["unsplit_reference"][k] == v for k, v in report["unsplit_reference"].items()),
            "numerical reference differs from the stored oracle")
    for oracle in (ref, ref["unsplit_reference"]):
        require(oracle["passed"] and oracle["greedy_match"] and oracle["max_abs_kv"] < 1e-2
                and oracle["max_abs_logits"] < 1e-2
                and [(r["request_id"], r["token_ids"], r["valid_kv"]) for r in oracle["requests"]]
                == [(r["id"], r["token_ids"], r["valid_kv"]) for r in report["requests"]],
                "NumPy model check failed")
    ex = report["execution"]
    require(ex["paired_steps"] == 2 and ex["peak_decode_batch"] == 2 and ex["commands"] == 198
            and ex["publications"] == 6, "unexpected work in tensor example")
    for backend in checks:
        raw = read(out / backend / "execution.json")
        audit_execution(raw, read(out / "requests.json"), report["requests"], plan, report["memory"],
                        int(backend == "sde-serial"))
        require(digest(out / backend / "actual.bin") == report["output_sha256"]
                and raw["decode_batches"] == ex["decode_batches"] and raw["commands"] == ex["commands"]
                and raw["paired_steps"] == (0 if backend == "sde-serial" else 2),
                f"{backend} output or work mismatch")
    primary = out / ("gem5-cross" if gem5 else "sde-cross")
    require(read(primary / "execution.json") == ex, "execution report mismatch")
    require(decode_output(primary / "actual.bin", read(out / "requests.json"), cfg, True, None)
            == report["requests"], "reported tokens disagree with raw capture")
    joint = g["epochs"][2]
    grid = joint["prefill_dispatch"]
    require(joint["prefill"] == 3 and set(joint["decodes"]) == {1, 2} and joint["rows"] == 17
            and joint["dispatch_verified"] and grid["projection_kernels"]["q"] == "tensor_m16_q_proj"
            and grid["projection_kernels"]["gate"] == "tensor_m32_gate_proj"
            and joint["decode_dispatch"] == dict(engine="DIMM-PIM", body_commands=46),
            "expected a 17-row Prefill with two independent ready decoders")
    require(sum(e.get("decode_dispatch", {}).get("body_commands", 0) for e in g["epochs"])
            == ex["commands"], "graph and runtime PIM counts differ")
    for req in report["requests"]:
        nodes = [n for n in g["nodes"] if n["request"] == req["id"]]
        visible = [n for n in nodes if n["op"] == "P_VISIBLE"]
        first_decode = min(n["epoch"] for n in nodes if n["op"].startswith("D_"))
        require(len(visible) == cfg["num_hidden_layers"]
                and max(n["epoch"] for n in visible) < first_decode and nodes[-1]["op"] == "RELEASE",
                "Decode must consume a completed prefix before slot release")
    result = dict(checks=checks, graph_events=g["count"], paired_steps=ex["paired_steps"],
                  commands=ex["commands"], paired_epoch=joint, output_sha256=report["output_sha256"],
                  reference=report["reference"], bundle_sha256=report["bundle_sha256"],
                  linked=verify_linked_projections(bundle), instruction_check=verified)
    if recompute:
        from oracle_hybrid import HybridReference, check
        # Recompute from the actual bytes on this machine. Last-bit errors can
        # differ between NumPy builds, so compare the decisions and tolerance.
        fresh = {}
        for name, tp, ftp in (("sharded", 4, 8), ("unsplit", 1, 1)):
            model = HybridReference(cfg, bundle / "weights.bin", tp, ftp)
            row = check(model, primary / "actual.bin", 1e-2)
            require(row["passed"] and row["greedy_match"] and row["max_abs_logits"] < 1e-2
                    and row["max_abs_kv"] < 1e-2, f"recomputed {name} reference failed")
            fresh[name] = {key: row[key] for key in ("max_abs_kv", "max_abs_logits", "greedy_match")}
        result["recomputed"] = fresh
    if gem5:
        device = report["device"]
        require(verified["counters_checked"] and report["memory"]["tensor_l2_bytes"] == 1048576
                and device["ring_counters"]["pimPrefillOverlapTicks"] == ex["paired_in_flight_ticks"] > 0
                and device["ring_counters"]["pimRingCommands"] == ex["commands"]
                and device["matrix_ops_per_core"][-1] == 0 and min(device["matrix_ops_per_core"][:8]) > 0,
                "inconsistent hardware work or missing Prefill/PIM overlap")
        result.update(matrix_ops_per_core=device["matrix_ops_per_core"],
                      pim_macs=device["pim_macs"], ring_counters=device["ring_counters"],
                      simulator_sha256=report["simulator_sha256"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="fresh directory, or a previous run with --audit")
    parser.add_argument("--gem5", action="store_true", help="include one nine-core DDR5-PIM check")
    parser.add_argument("--audit", action="store_true", help="read existing files without executing guests")
    args = parser.parse_args()
    if not args.audit:
        generate(args.root, args.gem5)
    print(json.dumps(audit(args.root, args.gem5, recompute=args.audit), indent=2))
