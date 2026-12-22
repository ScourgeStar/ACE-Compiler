"""Audit full-depth Serial/Cross controls and extract only matched epoch samples."""
import argparse
import configparser
from collections import Counter
import json
from pathlib import Path

import p5_cadence as bench
from ace_compiler.framework import digest, open_bundle, read, require
from ace_compiler.replay import read_arrivals
from ace_compiler.weights import normalize_config
from p4_provenance import fingerprint, reuse
from p4_window_audit import verify_run
from p5_pair_audit import DDR


def check_platform(folder, raw, k):
    cfg = configparser.RawConfigParser()
    cfg.read(folder/"config.ini")
    args = ["--prefill-slice-layers", str(k), "--prefill-threads", "4", "--decode-thread",
            "--replay", "../../../bundle_shared_t4/weights.bin", "batch.bin", "actual.bin"]
    require(raw["guest_args"] == args and raw["pim_detail"] and raw["pim_cacheable_io"]
            and raw["pim_quantum_divisor"] == 8 and raw["placement"] == "shared_ddr"
            and raw["dram"] == "ddr5_4ch" and raw["private_l2"] and raw["num_cores"] == 5
            and raw["mem_bytes"] == 2 << 30, "unexpected replay or memory model")
    for i in range(5):
        require(cfg[f"board.processor.cores{i}.core"]["type"] == "BaseO3CPU"
                and cfg.getint(f"board.cache_hierarchy.l2caches{i}", "size") == 512*1024,
                "wrong core type or L2")
    for i in range(4):
        dram = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(all(dram.getint(name) == value for name, value in DDR.items())
                and dram["pim_granularity"] == "rank" and dram.getfloat("pim_gflops_per_rank") == 128
                and dram.getfloat("pim_internal_bw_mult") == 4 and dram.getint("pim_cmd_launch_lat") == 150000,
                "wrong DDR or PIM model")


def match_events(left, right, inputs, depth):
    """Reconstruct exactly the M, B, mean input KV used by the C dispatcher."""
    lengths = {r["id"]: len(r["prompt"]) for r in inputs}
    # The first decode consumes the token already produced by Prefill.
    current = {rid: n+1 for rid, n in lengths.items()}
    samples, shapes, counts = [], [], Counter()
    fields = ("epoch", "prefill", "chunk", "layer_begin", "layer_end", "decodes")
    for i, (ser, crs) in enumerate(zip(left, right, strict=True)):
        require(ser["epoch"] == i and all(ser[k] == crs[k] for k in fields),
                f"different work at epoch {i}")
        shapes.append([ser[k] for k in fields])
        batch, rows = ser["decodes"], ser["chunk"]
        if batch:
            counts[len(batch)] += 1
            require(len(batch) == len(set(batch)) and ser["prefill"] not in batch
                    and all(r in current for r in batch),
                    "invalid cross-request batch")
            if rows:
                require(0 <= ser["layer_begin"] < ser["layer_end"] <= depth, "invalid layer range")
                a, b = (e["end_ns"] - e["start_ns"] for e in (ser, crs))
                require(a > 0 and b > 0, "empty epoch")
                samples.append(dict(epoch=i, rows=rows, batch=len(batch),
                                    kv=sum(current[r] for r in batch)//len(batch),
                                    begin=ser["layer_begin"], end=ser["layer_end"],
                                    serial_ns=a, cross_ns=b))
            for rid in batch:
                current[rid] += 1
    require(all(current[r["id"]] == lengths[r["id"]] + r["max_new_tokens"] for r in inputs),
            "decode length mismatch")
    return samples, {str(k): v for k, v in sorted(counts.items())}, fingerprint(shapes)


def controls(path):
    data = read(path)
    root, split = path.parent, data["split"]
    provenance = read(root/"provenance.json")
    require(provenance == data["provenance"] and provenance["suite"] == "depth28"
            and provenance["runner"] == "p5_cadence.py", "incorrect driver")
    cfg_path = root/"config.json"
    require(read(cfg_path) == bench.CONFIG, "wrong scaled model")
    bundle = root/f"bundle_{bench.BUNDLE}"
    build = dict(provenance=digest(root/"provenance.json"), config=digest(cfg_path), build=bench.OPTIONS)
    require(reuse(bundle, build, bench.BUILD_FILES), "missing model bundle")
    cfg, plan, manifest = open_bundle(bundle)
    require(cfg == normalize_config(bench.CONFIG) and manifest["source"] == "synthetic"
            and plan["placement"]["policy"] == "shared" and not plan["placement"]["replica_bytes"],
            "wrong model identity or weight placement")
    source = root/f"{split}.json"
    require(read(source) == bench.workload(split), "workload changed")
    requests = read_arrivals(source, cfg)
    refdir = root/f"functional_{split}"
    plain = [dict(id=r["id"], prompt=r["prompt"], max_new_tokens=r["max_new_tokens"]) for r in requests]
    reference_inputs = dict(bundle=digest(bundle/"receipt.json"), workload=fingerprint(plain))
    require(reuse(refdir, reference_inputs, ["result.json", "oracle.json",
            "sde-cross/actual.bin", "sde-serial/actual.bin"]), "missing functional capture")
    ref = read(refdir/"result.json")
    require(ref["verified"] and ref["reference"]["greedy_match"]
            and ref["output_sha256"] == digest(refdir/"sde-cross/actual.bin")
            == digest(refdir/"sde-serial/actual.bin"), "unverified functional reference")
    tokens = [r["token_ids"] for r in ref["requests"]]
    indexed = {row["tag"]: row for row in data["runs"]}
    require(len(indexed) == len(data["runs"]) and set(indexed) == {t[0] for t in bench.controls(split)},
            "require the complete 2x2x2 control matrix")
    pairs = {}
    for tag, k, b, policy in bench.controls(split):
        row = indexed[tag]
        args = dict(bundle=digest(bundle/"receipt.json"), elf=digest(bundle/"ace-gem5"),
                    requests=digest(source), grid="1x4", cores=5, threads=4, decode_thread=True,
                    attention="fused", k=k, ttft=bench.TTFT, tpot=bench.TPOT, slots=5, batch=b)
        report, audit = verify_run(bundle, cfg, plan, args, requests, row, tag, policy,
                                   int(policy == "serial"), provenance["tools"]["gem5.fast"])
        mem, ex, metrics = report["memory"], report["execution"], report["metrics"]
        case = root/"runs"/tag/f"gem5-{policy}"/"gem5"
        raw = read(case/"summary.json")
        check_platform(case, raw, k)
        require(raw["roi_us"] == (raw["roi_end_tick"]-raw["roi_begin_tick"])/1e6 > 0
                and row["roi_ms"] == raw["roi_us"]/1e3
                and row["pre_ovlp_us"] == raw["ring_counters"]["pimPrefillOverlapTicks"]/1e6
                and row["dram_rd_mib"] == raw["roi_metrics"]["dram_read_bytes_total"]/2**20
                and audit["refresh_deadline_misses"] == 0, f"{tag}: invalid ROI or DDR counters")
        require(tokens == [r["token_ids"] for r in report["requests"]] and row["batch"] == b
                and mem["decode_batch"] == ex["peak_decode_batch"] == b and mem["slots"] == 5
                and mem["capacity"] == 64 and mem["num_cores"] == 5 and mem["stable_argv"]
                and mem["pim_quantum_divisor"] == 8 and mem["pim_cacheable_io"]
                and mem["memory_gib"] == 2 and ex["prefill_layers"] == 28*len(requests)
                and metrics["output_tokens"] == sum(map(len, tokens)), f"{tag}: work mismatch")
        measured = dict(receipt_sha256=row["receipt_sha256"], policy=policy, elapsed_ns=audit["elapsed_ns"],
                        ttft_p99_ns=audit["ttft_p99_ns"], tpot_p99_ns=audit["tpot_p99_ns"],
                        itl_p99_ns=metrics["itl_ns"]["p99"], good_requests=audit["good_requests"],
                        tokens_per_second=metrics["output_tokens_per_s"], paired_steps=ex["paired_steps"],
                        host_blocks=audit["host_blk"], matrix_ops=report["device"]["matrix_ops"],
                        pim_macs=report["device"]["pim_macs"], commands=audit["pim_commands"],
                        dispatch_windows=audit["dispatch_windows"], max_quantum_ns=audit["max_quantum_ns"],
                        refresh_misses=audit["refresh_deadline_misses"],
                        kv_visibility_ticks=audit["kv_visibility_ticks"], overlap_us=row["pre_ovlp_us"],
                        dram_read_mib=row["dram_rd_mib"])
        pairs.setdefault((k, b), {})[policy] = measured, ex["timed_events"]
    cases, work = [], set()
    for (k, b), both in sorted(pairs.items()):
        ser, a = both["serial"]
        crs, c = both["cross"]
        samples, counts, schedule = match_events(a, c, requests, 28)
        require(len(samples) == crs["dispatch_windows"] == crs["paired_steps"]
                and not ser["paired_steps"] and crs["commands"] == ser["commands"]
                and any(s["batch"] == b for s in samples), "invalid pairing control")
        work.update((r["matrix_ops"], r["pim_macs"]) for r in (ser, crs))
        cases.append(dict(k=k, batch=b, serial=ser, cross=crs, batch_histogram=counts,
                          speedup=ser["elapsed_ns"]/crs["elapsed_ns"], schedule_sha256=schedule,
                          samples=samples))
    require(len(work) == 1, "different mathematical work across K/B")
    return dict(version=1, kind="matched_service_epochs", split=split,
                model_sha256=fingerprint(cfg), workload_sha256=digest(source),
                summary_sha256=digest(path), provenance_sha256=digest(root/"provenance.json"),
                tools=provenance["tools"], elf_sha256=digest(bundle/"ace-gem5"),
                weights_sha256=digest(bundle/"weights.bin"), revision=provenance["revision"],
                dirty=provenance["dirty"], tokens_sha256=fingerprint(tokens), total_tokens=sum(map(len, tokens)),
                reference=ref["reference"], unsplit_reference=ref["unsplit_reference"],
                hardware=dict(cores=5, private_l2=True, dram="ddr5_4ch", memory_gib=2,
                              pim_detail=True, quantum_divisor=8, cacheable_io=True),
                execution=dict(slots=5, placement="shared", grid="1x4", decode_thread=True,
                               max_seq=256, rows=64),
                cases=cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = controls(args.summary)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    for case in data["cases"]:
        print(case["k"], case["batch"], case["batch_histogram"], case["speedup"])
