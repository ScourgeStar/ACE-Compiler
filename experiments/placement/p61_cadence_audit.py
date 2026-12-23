"""Read-only replay of the SDE captures, all O3 receipts and the K/B lock."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"tests"))
from ace_compiler.framework import check_device, digest, open_bundle, read, require, write
from ace_compiler.graph import execution_from_result
from ace_compiler.replay import _audit, _decode, _encode, metrics, read_arrivals
from economics import evaluate
from framework.oracle import Reference, check as oracle_check
from p61_cadence import CFG, HERE, check, check_platform, design, fingerprint, match_events, workload


def arm(root, bundle, plan, cohort, case, requests, tokens, mode):
    k, batch, split = case["k"], case["batch"], cohort["split"]
    tag = f"{split}-k{k}-b{batch}-{mode}"
    out = root/"runs"/tag
    folder = out/f"gem5-{mode}"
    sim = folder/"gem5"
    files = [out/"result.json", folder/"actual.bin", folder/"batch.bin",
             sim/"config.ini", sim/"stats.txt", sim/"summary.json", sim/"guest.bin"]
    receipt = {str(p.relative_to(out)):digest(p) for p in files}
    require(receipt == read(out/"receipt.json") and fingerprint(receipt) == case[mode]["receipt_sha256"],
            f"{tag}: changed raw data or receipt")
    rep = read(out/"result.json")
    layout = rep["memory"]
    require(rep["policy"] == mode and rep["engine"] == "gem5" and rep["source"] == "synthetic"
            and rep["bundle_sha256"] == digest(bundle/"manifest.json")
            and rep["simulator_sha256"] == cohort["tools"]["gem5.fast"]
            and rep["requests_sha256"] == digest(out/"requests.json") and requests == read(out/"requests.json")
            and rep["output_sha256"] == digest(folder/"actual.bin")
            and layout["decode_batch"] == batch and layout["prefill_slice_layers"] == k
            and layout["stable_argv"] and layout["capacity"] == design()["capacity"],
            f"{tag}: workload or platform mismatch")
    serial = int(mode == "serial")
    with tempfile.TemporaryDirectory() as tmp:
        actual = Path(tmp)/"input"
        _encode(actual, requests, layout, serial)
        require(digest(actual) == digest(folder/"batch.bin"), "wrong encoded batch")
    runs = [json.loads(line.removeprefix("ACE_RUN_JSON ")) for line in
            (sim/"guest.bin").read_text().splitlines() if line.startswith("ACE_RUN_JSON ")]
    require(len(runs) == 1, "wrong number of guest records")
    ex = runs[0]
    rows, events = _decode(folder/"actual.bin", requests, ex, layout, CFG, None)
    _audit(requests, rows, events, ex, plan, layout, serial, False)
    dev = check_device(folder, CFG, rows, requests, ex, layout)
    m = metrics(rows, ex["elapsed_ns"])
    raw = read(sim/"summary.json")
    check_platform(sim, raw, k)
    ticks = raw["roi_end_tick"]-raw["roi_begin_tick"]
    require(ex == rep["execution"] and rows == rep["requests"] and dev == rep["device"]
            and m == rep["metrics"] and tokens == [r["token_ids"] for r in rows]
            and raw["roi_us"] == ticks/1e6 and ticks >= ex["elapsed_ns"]*1000,
            f"{tag}: token, time or device mismatch")
    graph = execution_from_result(bundle, out/"result.json")
    windows = [w for e in graph["epochs"] for w in e.get("dispatch_windows", [])]
    require(len(windows) == ex["dispatch_windows"], "incorrect dispatch schedule")
    slo = evaluate(rep, ttft_ns=design()["ttft_ns"], tpot_ns=design()["tpot_ns"])
    row = dict(receipt_sha256=fingerprint(receipt), policy=mode, elapsed_ns=m["elapsed_ns"],
               ttft_p99_ns=m["ttft_ns"]["p99"], tpot_p99_ns=m["tpot_ns"]["p99"],
               itl_p99_ns=m["itl_ns"]["p99"], good_requests=slo["good_requests"],
               tokens_per_second=m["output_tokens_per_s"], paired_steps=ex["paired_steps"],
               matrix_ops=dev["matrix_ops"], pim_macs=dev["pim_macs"], commands=ex["commands"],
               dispatch_windows=len(windows), roi_ticks=ticks,
               max_quantum_ns=max(c["MaxQuantumTicks"] for c in dev["channels"])/1000,
               refresh_misses=sum(c["RefreshDeadlineMisses"] for c in dev["channels"]))
    require(row == case[mode], f"{tag}: invalid timing")
    audit = dict(tag=tag, receipt_sha256=fingerprint(receipt),
                 kv_visibility_ticks=dev["detail_counters"]["pimKvVisibilityTicks"],
                 overlap_ticks=dev["ring_counters"]["pimPrefillOverlapTicks"],
                 host_blocks=raw["roi_metrics"]["host_pkts_blocked_by_pim"],
                 dram_read_bytes=raw["roi_metrics"]["dram_read_bytes_total"])
    return events, audit


def audit(root, archive=HERE):
    check(archive)
    source = read(root/"provenance.json")
    require(source["suite"] == "p61" and source["runner"] == "p61_cadence.py",
            "wrong driver")
    bundle = root/"bundle_shared_t4"
    cfg, plan, manifest = open_bundle(bundle)
    require(cfg == CFG and manifest["source"] == "synthetic" and manifest["tensor_parallel"] == 4
            and plan["placement"]["policy"] == "shared", "wrong bundle")
    data = dict(provenance=source, manifest_sha256=digest(bundle/"manifest.json"),
                elf_sha256=digest(bundle/"ace-gem5"), weights_sha256=digest(bundle/"weights.bin"),
                captures={}, runs=[])
    for split in ("train", "test"):
        cohort = read(archive/f"p61_{split}.json")
        require(cohort["provenance_sha256"] == digest(root/"provenance.json")
                and cohort["tools"] == source["tools"] and cohort["revision"] == source["revision"]
                and cohort["dirty"] is source["dirty"] and cohort["elf_sha256"] == data["elf_sha256"]
                and cohort["weights_sha256"] == data["weights_sha256"], "unmatched source")
        trace = root/f"{split}.json"
        require(read(trace) == workload(split) and digest(trace) == cohort["workload_sha256"], "wrong split")
        requests = read_arrivals(trace, cfg)
        sd = root/f"sde-{split}"
        ref = read(sd/"result.json")
        raw = sd/"sde-cross/actual.bin"
        oracle = oracle_check(Reference(cfg, bundle/"weights.bin", 4), raw, 1e-2)
        tokens = [r["token_ids"] for r in oracle["requests"]]
        require(ref["verified"] and oracle["passed"] and ref["bundle_sha256"] == data["manifest_sha256"]
                and ref["output_sha256"] == digest(raw) == digest(sd/"sde-serial/actual.bin")
                and ref["reference"] == cohort["reference"] and fingerprint(tokens) == cohort["tokens_sha256"]
                and all(ref["reference"][k] == oracle[k] for k in
                        ("atol", "max_abs_logits", "max_abs_kv", "greedy_match")), "unverified SDE capture")
        data["captures"][split] = digest(raw)
        for case in cohort["cases"]:
            events = []
            for mode in ("serial", "cross"):
                ev, row = arm(root, bundle, plan, cohort, case, requests, tokens, mode)
                events.append(ev)
                data["runs"].append(row)
            require(match_events(*events, requests, cfg["num_hidden_layers"]) ==
                    (case["samples"], case["batch_histogram"], case["schedule_sha256"]),
                    "paired epochs differ")
    return data


def verify(data, archive=HERE):
    check(archive)
    source = data["provenance"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"provenance.json"
        write(path, source)
        sha = digest(path)
    receipts = {}
    for split in ("train", "test"):
        cohort = read(archive/f"p61_{split}.json")
        require(cohort["provenance_sha256"] == sha and source["tools"] == cohort["tools"]
                and data["elf_sha256"] == cohort["elf_sha256"]
                and data["weights_sha256"] == cohort["weights_sha256"], "changed artifacts")
        for c in cohort["cases"]:
            for mode in ("serial", "cross"):
                receipts[f"{split}-k{c['k']}-b{c['batch']}-{mode}"] = c[mode]["receipt_sha256"]
    require(len(data["runs"]) == len(receipts) == 16
            and {r["tag"]:r["receipt_sha256"] for r in data["runs"]} == receipts
            and set(data["captures"]) == {"train", "test"} and len(set(data["captures"].values())) == 2
            and all(r["kv_visibility_ticks"] >= 0 and r["host_blocks"] >= 0 and r["dram_read_bytes"] > 0
                    and r["overlap_ticks"] >= 0 for r in data["runs"]), "invalid receipt index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--archive", type=Path, default=HERE)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    saved = opts.archive/"p61_cadence_evidence.json"
    if opts.raw:
        data = audit(opts.raw.resolve(), opts.archive)
        verify(data, opts.archive)
        if opts.out:
            require(not opts.out.exists(), "refuse to overwrite existing audit")
            write(opts.out, data)
        else:
            require(read(saved) == data, "raw audit differs from archive")
    else:
        require(not opts.out, "--out needs --raw")
        verify(read(saved), opts.archive)
    print("Validated P6.1 cadence receipts", "with raw captures" if opts.raw else "from the archive")
