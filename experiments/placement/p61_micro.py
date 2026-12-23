"""Matched O3 controls for three Decode grouping widths on a nonzero TP4 fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import configparser
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"python"))
from ace_compiler.framework import build, digest, open_bundle, read, require, run, write
from ace_compiler.graph import execution_from_result
from ace_compiler.replay import read_arrivals, replay
from ace_compiler.weights import normalize_config
import p4_provenance as cache

ARCHIVE = HERE/"p61_micro.json"
CONFIG = HERE/"p6_grid_config.json"
WIDTHS, MODES = (1, 2, 0), ("cross", "serial")
REQUESTS = [dict(id=i, prompt=[(11*i+7*j) % 64 for j in range(m)], max_new_tokens=6-i)
            for i, m in enumerate((2, 4, 6, 8, 64), 1)]
TRACE = [dict(r, arrival_ns=0) for r in REQUESTS]
BUILD = dict(placement="shared", fast_runtime=True, tail_tiles=True,
             pim_lm_head=True, tensor_parallel=4)
RUNTIME = dict(slots=5, prefill_threads=4, decode_thread=True, decode_batch=4,
               memory_gib=2, prefill_slice_layers=0)
SIM = dict(private_l2=True, num_cores=5, pim_detail=True, pim_cacheable_io=True,
           pim_quantum_divisor=8, stable_argv=True)
DDR = dict(ranks_per_channel=2, banks_per_rank=32, bank_groups_per_rank=8,
           tREFI=3900000, tRFC=295000, pim_quantum_divisor=8, pim_host_turn_window=0,
           pim_cmd_launch_lat=150000, pim_gflops_per_rank=128, pim_internal_bw_mult=4)
SDE_FILES = ["result.json", "oracle.json", "sde-serial/actual.bin", "sde-cross/actual.bin"]


def files(mode):
    return ["result.json", "requests.json"] + [f"gem5-{mode}/{name}" for name in (
        "actual.bin", "batch.bin", "gem5/stats.txt", "gem5/config.ini",
        "gem5/summary.json", "gem5/guest.bin")]


def inputs(root, w):
    return dict(provenance=digest(root/"provenance.json"), bundle=digest(root/f"m{w}"/"manifest.json"),
                workload=cache.fingerprint(TRACE))


def measure(out, jobs):
    root = cache.experiment(out, "p61_micro", __file__, [CONFIG, ROOT/"tests/framework/oracle.py",
                            ROOT/"tests/cross_request/oracle.py"], fresh=True)
    print(root, flush=True)
    write(root/"requests.json", REQUESTS)
    write(root/"trace.json", TRACE)
    for w in WIDTHS:
        bundle, sde = root/f"m{w}", root/f"sde{w}"
        build(CONFIG, None, bundle, decode_micro_batch=w, **BUILD)
        report = run(bundle, root/"requests.json", sde, engine="sde", policy="cross",
                     verify=True, **RUNTIME)
        require(report["verified"] and report["reference"]["greedy_match"], "SDE preflight failed")
        cache.finish(sde, inputs(root, w), SDE_FILES)
        print("SDE verified", w, report["execution"]["decode_batches"], flush=True)

    def case(key):
        w, mode = key
        folder = root/f"m{w}_{mode}"
        report = replay(root/f"m{w}", root/"trace.json", folder, engine="gem5",
                        policy=mode, **RUNTIME, **SIM)
        cache.finish(folder, inputs(root, w), files(mode))
        print("O3 complete", key, report["execution"]["commands"],
              report["execution"]["elapsed_ns"], flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(case, [(w, mode) for mode in MODES for w in WIDTHS]))
    return root


def platform(folder):
    raw = read(folder/"summary.json")
    cfg = configparser.RawConfigParser()
    cfg.read(folder/"config.ini")
    require(raw["dram"] == "ddr5_4ch" and raw["placement"] == "shared_ddr"
            and raw["num_cores"] == 5 and raw["mem_bytes"] == 2 << 30 and raw["private_l2"]
            and raw["pim_detail"] and raw["pim_cacheable_io"], "wrong O3 machine")
    for i in range(5):
        require(cfg[f"board.processor.cores{i}.core"]["type"] == "BaseO3CPU"
                and cfg.getint(f"board.cache_hierarchy.l2caches{i}", "size") == 512*1024,
                "wrong core type or L2")
    for i in range(4):
        d = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(all(d.getfloat(k) == v for k, v in DDR.items()) and d["pim_granularity"] == "rank"
                and not d.getboolean("pim_rank_stagger") and not d.getboolean("pim_dual_row_buffer"),
                "wrong PIM timing profile")
    return raw


def collect_case(root, w, mode, cfg, tokens):
    folder = root/f"m{w}_{mode}"
    require(cache.reuse(folder, inputs(root, w), files(mode)), "missing O3 receipt")
    report = read(folder/"result.json")
    graph = execution_from_result(root/f"m{w}", folder/"result.json")
    sim = folder/f"gem5-{mode}"/"gem5"
    raw = platform(sim)
    ex, dev, mem = (report[k] for k in ("execution", "device", "memory"))
    require(report["policy"] == mode and report["engine"] == report["clock"] == "gem5"
            and report["simulator_sha256"] == read(root/"provenance.json")["tools"]["gem5.fast"]
            and report["source"] == "synthetic" and not report.get("timing_only")
            and read(folder/"requests.json") == read_arrivals(root/"trace.json", cfg)
            and [r["token_ids"] for r in report["requests"]] == tokens
            and report["output_sha256"] == digest(sim.parent/"actual.bin")
            and all(mem.get(k, 0) == v for k, v in {**RUNTIME, **SIM, **BUILD}.items())
            and mem.get("decode_micro_batch", 0) == w, "wrong cohort or guest")
    heads = [n for n in graph["nodes"] if n["op"] == "LM_HEAD"]
    require(len(heads) == 15 and all(n["engine"] == "PIM" for n in heads)
            and ex["decode_steps"] == 10 and ex["peak_decode_batch"] == 4
            and ex["publications"] == 10 and not graph["slot_reuse"], "wrong executed graph")
    groups = [e.get("decode_micro_batches", [e["decodes"]] if e["decodes"] else [])
              for e in graph["epochs"]]
    c, ring, channels = dev["detail_counters"], dev["ring_counters"], dev["channels"]
    require(len(channels) == 4 and dev["roi_begin_tick"] == raw["roi_begin_tick"]
            and dev["roi_end_tick"] == raw["roi_end_tick"] and c == raw["detail_counters"]
            and ring == raw["ring_counters"] and ex["commands"] == c["pimDetailedCommands"]
            == ring["pimRingCommands"] and ex["paired_in_flight_ticks"] == ring["pimPrefillOverlapTicks"],
            "ROI or PIM counter mismatch")
    return dict(receipt_sha256=digest(folder/"receipt.json"), policy=mode,
                events=ex["timed_events"], groups=groups, elapsed_ns=ex["elapsed_ns"],
                paired_steps=ex["paired_steps"], paired_decode_steps=ex["paired_decode_steps"],
                overlap_ticks=ex["paired_in_flight_ticks"], commands=ex["commands"],
                matrix_ops=dev["matrix_ops"], matrix_ops_per_core=dev["matrix_ops_per_core"],
                pim_macs=dev["pim_macs"], matrix_bytes=sum(ch["MatrixBytes"] for ch in channels),
                roi_begin_tick=dev["roi_begin_tick"], roi_end_tick=dev["roi_end_tick"],
                refresh_misses=sum(ch["RefreshDeadlineMisses"] for ch in channels),
                max_quantum_ns=max(ch["MaxQuantumTicks"] for ch in channels)/1000,
                kv_publications=c["pimKvPublications"], kv_visible_bytes=c["pimKvVisibleBytes"],
                kv_visibility_ticks=c["pimKvVisibilityTicks"], burst_bytes=c["pimBurstBytes"],
                row_conflicts=raw["roi_metrics"]["pim_row_conflicts_caused"],
                host_blocked=raw["roi_metrics"]["host_pkts_blocked_by_pim"])


def collect(root):
    cfg = normalize_config(read(CONFIG))
    prov = read(root/"provenance.json")
    require(prov["suite"] == "p61_micro" and read(root/"requests.json") == REQUESTS
            and read(root/"trace.json") == TRACE, "wrong experiment or workload")
    rows = []
    for w in WIDTHS:
        bundle, sde = root/f"m{w}", root/f"sde{w}"
        model, plan, manifest = open_bundle(bundle)
        ref = read(sde/"result.json")
        require(cache.reuse(sde, inputs(root, w), SDE_FILES) and cfg == model
                and manifest["source"] == "synthetic" and manifest["tensor_parallel"] == 4
                and manifest["ace_opt_sha256"] == prov["tools"]["ace-opt"]
                and plan.get("decode_micro_batch", 0) == w and plan["lm_head"]["engine"] == "PIM"
                and not plan["placement"]["replica_bytes"] and ref["verified"]
                and ref["bundle_sha256"] == digest(bundle/"manifest.json")
                and ref["output_sha256"] == digest(sde/"sde-cross"/"actual.bin")
                == digest(sde/"sde-serial"/"actual.bin"), "wrong model or SDE verification")
        tokens = [r["token_ids"] for r in ref["requests"]]
        cases = [collect_case(root, w, mode, cfg, tokens) for mode in MODES]
        rows.append(dict(width=w, tokens=tokens, reference=ref["reference"], cases=cases,
                         weights_sha256=digest(bundle/"weights.bin"), sde_sha256=digest(bundle/"ace-sde"),
                         elf_sha256=digest(bundle/"ace-gem5"), output_sha256=ref["output_sha256"],
                         receipt_sha256=digest(sde/"receipt.json")))
    data = dict(version=1, model_sha256=cache.fingerprint(cfg), workload_sha256=cache.fingerprint(TRACE),
                build=BUILD, runtime=RUNTIME, simulator=SIM, ddr=DDR, provenance_sha256=digest(root/"provenance.json"),
                tools=prov["tools"], revision=prov["revision"], dirty=prov["dirty"], rows=rows)
    return dict(data, sha256=cache.fingerprint(data))


def check(data):
    cfg = normalize_config(read(CONFIG))
    rows = data["rows"]
    require(data["sha256"] == cache.fingerprint({k: v for k, v in data.items() if k != "sha256"})
            and data["version"] == 1 and data["model_sha256"] == cache.fingerprint(cfg)
            and data["workload_sha256"] == cache.fingerprint(TRACE) and data["build"] == BUILD
            and data["runtime"] == RUNTIME and data["simulator"] == SIM and data["ddr"] == DDR
            and [r["width"] for r in rows] == list(WIDTHS), "damaged archive or changed design")
    lengths = [r["max_new_tokens"] for r in REQUESTS]
    positions = sum(sum(range(len(r["prompt"])+1, len(r["prompt"])+r["max_new_tokens"])) for r in REQUESTS)
    d, f, v, layers = (cfg[k] for k in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers"))
    require((d, f, v, layers) == (128, 256, 64, 2) and cfg["num_attention_heads"] ==
            cfg["num_key_value_heads"] == 4, "unexpected model shape")
    weights = d*(4*d+3*f)
    matrix = layers*weights*(4*16+64)//512
    macs = layers*(10*weights+2*d*positions)+15*d*v
    receipts = set()
    for row in rows:
        w, ref = row["width"], row["reference"]
        require(ref["greedy_match"] is True and ref["tensor_parallel"] == 4
                and all(0 <= ref[k] < ref["atol"] <= 0.01 for k in ("max_abs_logits", "max_abs_kv"))
                and [len(t) for t in row["tokens"]] == lengths and all(0 <= i < v for t in row["tokens"] for i in t)
                and all(row[k] == rows[0][k] for k in ("tokens", "weights_sha256", "output_sha256"))
                and [c["policy"] for c in row["cases"]] == list(MODES), "unequal SDE or incomplete O3 controls")
        receipts.add(row["receipt_sha256"])
        for case in row["cases"]:
            receipts.add(case["receipt_sha256"])
            cross = case["policy"] == "cross"
            elapsed = case["elapsed_ns"]
            roi = case["roi_end_tick"] - case["roi_begin_tick"]
            require(case["roi_begin_tick"] > 0 and 0 < elapsed*1000 <= roi
                    and case["paired_steps"] == 4*cross and case["paired_decode_steps"] == 10*cross
                    and 0 <= case["overlap_ticks"] <= roi and (case["overlap_ticks"] > 0) == cross,
                    "wrong pairing or ROI")
            prev, cursor, groups = 0, 1, []
            for i, (event, req) in enumerate(zip(case["events"], REQUESTS, strict=True)):
                batch = event["decodes"]
                ready = sorted(range(1, i+1), key=lambda rid: (rid-cursor) % RUNTIME["slots"])
                require(event["epoch"] == i and event["prefill"] == req["id"]
                        and event["chunk"] == len(req["prompt"]) and batch == ready
                        and prev <= event["start_ns"] < event["end_ns"] <= elapsed, "wrong replay sequence")
                if ready:
                    cursor = ready[-1]+1
                prev = event["end_ns"]
                width = w or 4
                groups.append([batch[j:j+width] for j in range(0, i, width)])
            n = sum(map(len, groups))
            # One BF16 matrix scan per projection group and head snapshot.
            # Attention still reads a distinct K/V history for every request.
            matrix_bytes = 2*(layers*(n*weights+2*d*positions)+9*d*v)
            require(case["groups"] == groups and case["commands"] == layers*(7*n+8*10)+9
                    and case["matrix_ops"] == matrix and case["matrix_ops_per_core"] == [matrix//4]*4+[0]
                    and case["pim_macs"] == macs and case["kv_publications"] == 30
                    and case["kv_visible_bytes"] == 4*d*layers*(84+10)
                    and case["kv_visibility_ticks"] >= 30*20000 and case["refresh_misses"] == 0
                    and 0 < case["max_quantum_ns"] < DDR["tREFI"]/1000 and case["burst_bytes"] % 64 == 0
                    and case["matrix_bytes"] == matrix_bytes <= case["burst_bytes"]
                    and min(case["host_blocked"], case["row_conflicts"]) >= 0, "wrong work or DDR counters")
            print(w, case["policy"], case["commands"], elapsed, event["end_ns"]-event["start_ns"])
    hashes = [data["provenance_sha256"], *data["tools"].values(), *receipts]
    for key in ("elf_sha256", "sde_sha256", "weights_sha256", "output_sha256"):
        hashes.extend(row[key] for row in rows)
    require(len(receipts) == 9 and len({r["elf_sha256"] for r in rows}) == 3
            and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "duplicate runs or missing hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--out", type=Path, help="measure in a fresh experiment directory")
    command.add_argument("--audit", type=Path, help="recheck raw receipts against the archive")
    command.add_argument("--check", nargs="?", type=Path, const=ARCHIVE, help="portable archive check")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.check:
        check(read(args.check))
    else:
        root = args.audit or measure(args.out, args.jobs)
        data = collect(root)
        check(data)
        if args.out:
            write(root/ARCHIVE.name, data)
        require(read(root/ARCHIVE.name) == data, "raw experiment differs from archive")
