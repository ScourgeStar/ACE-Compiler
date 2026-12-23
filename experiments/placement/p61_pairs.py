"""Audit completed P6.1 two-layer O3 runs across original and retry roots.

Only a verified receipt can enter the timing table. A partial report requires
--partial on both creation and replay. Throughput counts two-layer work only.
"""
import argparse
import configparser
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import bench_p6_7b as bench
from ace_compiler.framework import digest, read, require
from ace_compiler.weights import normalize_config
from p5_channels import COUNTERS, extract
from p5_pair_audit import DDR, check_config, save

SUITE = "p61_small_batch"
ELF = "qwen7b-tp-gem5"
BUNDLE = "shared_t4_f8"
BUILD_FILES = ("manifest.json", "config.json", "plan.json", ELF)
RUN_FILES = ("summary.json", "stats.txt", "guest.bin", "config.ini")
TOOLS = ("ace-opt", "gem5.fast", "se", "gcc", "mlir-translate", "llc")
SOURCES = ("experiments/placement/bench_p6_7b.py", "experiments/placement/qwen7b_tp_driver.c",
           "runtime/ace_nn_ops_avx10.c")
PHASES = ("norm_us", "qkv_us", "attn_o_us", "reduce_o_us", "ffn_us", "reduce_down_us")
TIMES = (*PHASES, "barrier_us", "prefill_us", "decode_us")
EXTRA = {"read": "bytesRead::total", "write": "bytesWritten::total", "matrix": "pimMatrixBytes"}
FAILURES = {"panic:": "panic", "segmentation fault": "segmentation_fault", "fatal:": "fatal",
            "simulate() limit reached": "tick_limit"}
PROJECTION_MACS = 2 * 3584 * (2 * 3584 + 2 * 512 + 3 * 18944)
PROJECTION_BYTES = 2 * PROJECTION_MACS


def tasks(root):
    return {t[1]: t for t in bench.make_cases(root, SUITE)}


def file_hash(data):
    """SHA of framework.write() output, including its final LF."""
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()


def hashes(values, names):
    require(set(values) == set(names) and all(re.fullmatch("[a-f0-9]{64}", v) for v in values.values()),
            "invalid artifact identity")


def bundle_inputs(provenance):
    return dict(provenance=provenance, config=file_hash(bench.QWEN7B_2L_CFG), build=bench.BUNDLES[BUNDLE])


def run_inputs(task, source):
    args = [*task[7:12], *task[13:15], "fused", task[15], bench.WIN_BYTES]
    return dict(bundle=source["bundle_sha256"], elf=source["build"][ELF], guest_args=list(map(str, args)),
                placement=task[3], cores=task[12], sim_extra=list(task[16]))


def receipt_hash(inputs, files, names):
    hashes(files, names)
    return file_hash(dict(inputs=inputs, sha256={name: files[name] for name in names}))


def metadata(root):
    prov = read(root/"provenance.json")
    require(prov["version"] == 1 and prov["suite"] == "current" and prov["runner"] == "bench_p6_7b.py",
            "wrong provenance")
    folder = root/f"bundle_{BUNDLE}"
    sha = digest(root/"provenance.json")
    require(bench.cache.reuse(folder, bundle_inputs(sha), BUILD_FILES), "missing driver receipt")
    build = read(folder/"receipt.json")["sha256"]
    manifest, plan = read(folder/"manifest.json"), read(folder/"plan.json")
    require(read(folder/"config.json") == normalize_config(bench.QWEN7B_2L_CFG)
            and manifest["source"] == "zero-timing" and manifest["timing_only"]
            and manifest["fast_runtime"] and manifest["tail_tiles"]
            and manifest["tensor_parallel"] == 4 and manifest["ffn_tensor_parallel"] == 8
            and manifest["ace_opt_sha256"] == prov["tools"]["ace-opt"]
            and all(manifest["sha256"][f] == build[f] for f in ("config.json", "plan.json"))
            and (folder/"weights.bin").stat().st_size == 8 and (folder/"weights.bin").read_bytes() == b"ACEZWT00"
            and manifest["sha256"]["weights.bin"] == digest(folder/"weights.bin"),
            "wrong model or timing fixture")
    placement = plan["placement"]
    require(placement["policy"] == "shared" and placement["masks"] == [0, 0]
            and placement["replica_bytes"] == 0 and placement["projection_bytes"] == PROJECTION_BYTES
            and plan["prefill_channel_mask"] == plan["pim_channel_mask"] == 15
            and plan["layer_channels"] == [15, 15] and plan["layer_skew"] == 0, "wrong placement")
    return dict(provenance_sha256=sha, bundle_sha256=digest(folder/"receipt.json"), build=build,
                revision=prov["revision"], dirty=prov["dirty"], tools=prov["tools"],
                files={k: prov["files"][k] for k in SOURCES})


def read_completed(task, source):
    """Give the benchmark parser an existing, private, verified cache entry.

    run_case would run gem5 on a missing directory. Even if another worker
    moves the original after verification, the parser only sees this copy.
    """
    root, tag, _, _, _, _, elf = task[:7]
    run = root/"runs"/tag
    inputs = run_inputs(task, source)
    require((run/"receipt.json").is_file() and bench.cache.reuse(run, inputs, RUN_FILES),
            "no verified run receipt")
    with TemporaryDirectory() as temp:
        snapshot = Path(temp)
        target = snapshot/"runs"/tag
        target.mkdir(parents=True)
        bundle = snapshot/elf.parent.name
        bundle.mkdir()
        for folder, dest, names in ((root, snapshot, ("provenance.json",)),
                                    (elf.parent, bundle, (ELF, "receipt.json")),
                                    (run, target, (*RUN_FILES, "receipt.json"))):
            for name in names:
                shutil.copyfile(folder/name, dest/name)
        require(digest(snapshot/"provenance.json") == source["provenance_sha256"]
                and digest(bundle/ELF) == inputs["elf"] and digest(bundle/"receipt.json") == inputs["bundle"]
                and bench.cache.reuse(target, inputs, RUN_FILES), "snapshot mismatch")
        row = bench.run_case(tasks(snapshot)[tag])
        return verify_raw(target, row, inputs["guest_args"])


def verify_raw(run, row, args):
    raw = read(run/"summary.json")
    require(raw["guest_args"] == args and raw["num_cores"] == 9 and raw["placement"] == "shared_ddr"
            and not raw["cpu_only"] and raw["pim_quantum_divisor"] == 8
            and all(raw[k] for k in ("private_l2", "addressed_pim", "wide_mmio", "wide_pim", "pim_cacheable_io"))
            and raw["mem_bytes"] == bench.MEM_BYTES and raw["pim_window_bytes"] == bench.WIN_BYTES
            and raw["pim_window_pa"] == bench.MEM_BYTES-bench.WIN_BYTES, "wrong machine or arguments")
    path = run/"config.ini"
    require(check_config(path, args, 9, staged=False) == 46, "uncontrolled launch path")
    cfg = configparser.RawConfigParser()
    cfg.read(path)
    guest = next(cfg[s]["executable"] for s in cfg if "executable" in cfg[s])
    require(re.fullmatch(r"/tmp/ace-p6-calibrated-[a-z0-9_]{8}/qwen7b-tp-gem5", guest), "wrong guest")
    for i in range(4):
        d = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(d.getboolean("enable_ddr_dimm_pim") and d["addr_mapping"] == "RoRaBaCoCh"
                and d["pim_granularity"] == "rank" and d.getint("pim_host_turn_window") == 0
                and not d.getboolean("pim_dual_row_buffer") and not d.getboolean("pim_rank_stagger"),
                "wrong controller mode")
    channel = extract(run/"receipt.json")
    roi = (run/"stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics", 1)[0]
    for key, value in (("simTicks", channel["ticks"]), ("simFreq", 10**12)):
        require(re.findall(r"^"+key+r"\s+(\d+)\s", roi, re.M) == [str(value)], "wrong ROI clock")
    committed = re.findall(r"^board\.processor\.cores(\d+)\.core\.commitStats0\."
                           r"committedInstType::MatrixOP\s+(\d+)\s", roi, re.M)
    require([(int(i), int(n)) for i, n in committed] == list(enumerate(row["per_core_matrix_ops"])),
            "missing or repeated O3 core counter")
    metrics, ctr, ring = raw["roi_metrics"], raw["detail_counters"], raw["ring_counters"]
    for key, stat in EXTRA.items():
        matches = sorted(re.findall(r"^board\.memory\.mem_ctrl(\d+)\.dram\."+stat+r"\s+(\d+)\s", roi, re.M))
        require([ch for ch, _ in matches] == list("0123"), "missing channel bytes")
        counts = channel[key] = [int(v) for _, v in matches]
        if key != "matrix":
            require(counts == metrics[f"dram_{key}_bytes_per_ch"]
                    and sum(counts) == metrics[f"dram_{key}_bytes_total"], "DDR summary mismatch")
    guest = bench.parse_tp_json(run/"guest.bin")
    require((run/"guest.bin").read_bytes().count(b"ACE_TP_JSON ") == 1 and guest["attn_order"] == "fused"
            and guest["commands"] == ring["pimRingCommands"] == ctr["pimDetailedCommands"]
            and guest["prefill_ovlp_ticks"] == ring["pimPrefillOverlapTicks"]
            and ctr["pimRankJobs"] == metrics["pim_ops_submitted"] == metrics["pim_chunks_completed"]
            and sum(channel["hostPktsBlockedByPim"]) == metrics["host_pkts_blocked_by_pim"],
            "guest or summary counters disagree")
    return dict(guest_args=args, artifacts=read(run/"receipt.json")["sha256"], channels=channel,
                roi_begin_tick=raw["roi_begin_tick"], roi_end_tick=raw["roi_end_tick"],
                roi_2l_us=row["roi_2l_us"], per_core_matrix_ops=row["per_core_matrix_ops"],
                independent_decode_requests=guest["independent_decode_requests"],
                commands=guest["commands"], kv_publications=ctr["pimKvPublications"],
                kv_visible_bytes=ctr["pimKvVisibleBytes"], pim_burst_bytes=ctr["pimBurstBytes"],
                active_ticks=ring["pimActiveWindowTicks"], overlap_ticks=ring["pimTrueOverlapTicks"],
                prefill_overlap_ticks=guest["prefill_ovlp_ticks"], phase_prof={k: guest[k] for k in TIMES})


def verify_row(task, source, r):
    inputs = run_inputs(task, source)
    c = r["channels"]
    require(r["guest_args"] == inputs["guest_args"] and
            c["receipt_sha256"] == receipt_hash(inputs, r["artifacts"], RUN_FILES), "wrong run identity")
    mode, m, b, kv = task[7:11]
    p, d = (0 if mode == "decode" else m), (0 if mode == "prefill" else b)
    ticks, us = c["ticks"], r["roi_2l_us"]
    require(r["roi_begin_tick"] > 0 and r["roi_end_tick"]-r["roi_begin_tick"] == ticks
            and us == ticks/1e6 > 0, "invalid ROI")
    require(type(ticks) is int and set(c) == {*COUNTERS, *EXTRA, "ticks", "receipt_sha256"} and
            all(len(c[k]) == 4 and all(type(n) is int and n >= 0 for n in c[k]) for k in (*COUNTERS, *EXTRA)),
            "invalid channel data")
    expected = DDR["ranks_per_channel"] * ticks / DDR["tREFI"]
    require(all(c["read"]) and max(abs(n-expected) for n in c["pimRefreshCount"]) <= 4
            and not any(c["pimRefreshDeadlineMisses"])
            and c["pimOpsSubmitted"] == c["pimChunksCompleted"]
            and bool(sum(c["pimOpsSubmitted"])) == bool(d) == bool(max(c["pimMaxQuantumTicks"]))
            and all(q >= n for q, n in zip(c["pimQuantaCompleted"], c["pimChunksCompleted"])),
            "refresh or completion mismatch")
    matrix_bytes = PROJECTION_BYTES + 4096*d*(kv+1) if d else 0
    require(r["per_core_matrix_ops"] == [p*PROJECTION_MACS//512//8]*8+[0]
            and sum(c["pimMacOps"]) == d*(PROJECTION_MACS+2*3584*2*(kv+1))
            and sum(c["matrix"]) == matrix_bytes and r["pim_burst_bytes"] == matrix_bytes+4096*d
            and r["independent_decode_requests"] == d and r["commands"] == (14+16*d if d else 0)
            and r["kv_publications"] == 2*d and r["kv_visible_bytes"] == 4096*d,
            "unexpected work, ownership or KV traffic")
    require(0 <= r["prefill_overlap_ticks"] <= r["overlap_ticks"] <= r["active_ticks"] <= ticks
            and bool(r["active_ticks"]) == bool(d) and bool(r["prefill_overlap_ticks"]) == (mode == "cross"),
            "inconsistent PIM overlap")
    t = r["phase_prof"]
    # Dispatch times include barrier waits. The guest rounds each field to 1 ns.
    require(set(t) == set(TIMES) and all(math.isfinite(v) and 0 <= v <= us+.001 for v in t.values())
            and all(bool(t[k]) == bool(p) for k in (*PHASES, "prefill_us"))
            and bool(t["decode_us"]) == bool(d) and t["barrier_us"] <= t["prefill_us"]
            and sum(t[k] for k in PHASES) <= t["prefill_us"]+.004
            and (mode == "cross" or t["prefill_us"]+t["decode_us"] <= us+.001), "invalid phase profile")
    return dict(prefill_tokens_per_s_2l=1e6*p/us, decode_tokens_per_s_2l=1e6*d/us)


ROW_KEYS = set("""guest_args artifacts channels roi_begin_tick roi_end_tick roi_2l_us per_core_matrix_ops
independent_decode_requests commands kv_publications kv_visible_bytes pim_burst_bytes active_ticks
overlap_ticks prefill_overlap_ticks phase_prof""".split())


def report(source, rows, failures, partial=False):
    matrix = tasks(Path("."))
    require(set(source) == {"provenance_sha256", "bundle_sha256", "build", "revision", "dirty", "tools", "files"}
            and re.fullmatch("[a-f0-9]{40}", source["revision"]) and type(source["dirty"]) is bool
            and re.fullmatch("[a-f0-9]{64}", source["provenance_sha256"])
            and source["bundle_sha256"] == receipt_hash(bundle_inputs(source["provenance_sha256"]),
                                                       source["build"], BUILD_FILES), "invalid build identity")
    hashes(source["tools"], TOOLS)
    hashes(source["files"], SOURCES)
    require(set(rows) <= set(matrix), "unrecognized timing")
    for f in failures:
        require(set(f) == {"tag", "status", "log_sha256"} and f["tag"] in matrix
                and f["status"] in FAILURES.values() and re.fullmatch("[a-f0-9]{64}", f["log_sha256"]),
                "invalid failure record")
    missing = sorted(set(matrix)-set(rows))
    require(partial or not missing, f"{len(missing)} runs missing, use --partial for an incomplete report")
    rates, groups = {}, {}
    for tag, r in rows.items():
        require(set(r) == ROW_KEYS, "unexpected row schema")
        rates[tag] = verify_row(matrix[tag], source, r)
        shape, mode = tag.rsplit("_", 1)
        groups.setdefault(shape, {})[mode] = r["roi_2l_us"]
    pairs = {}
    for shape, times in groups.items():
        if len(times) == 4:
            pairs[shape] = dict(serial_over_cross=times["serial"]/times["cross"],
                                standalone_sum_over_cross=(times["prefill"]+times["decode"])/times["cross"])
    data = dict(version=1, suite=SUITE, weights="zero-timing", layers=2, ddr=DDR, source=source,
                complete=not missing, missing=missing, failures=failures, rows=rows, rates=rates, pairs=pairs)
    return dict(data, sha256=bench.cache.fingerprint(data))


def collect(roots, partial=False):
    source, rows, failures = None, {}, []
    for root in roots:
        identity = metadata(root)
        require(source is None or source == identity, "different experiment, compiler or driver")
        source = identity
        for tag, task in tasks(root).items():
            run = root/"runs"/tag
            if (run/"receipt.json").is_file():
                require(tag not in rows, "duplicate completed run")
                rows[tag] = read_completed(task, source)
            elif (run/"run.log").is_file():
                log = (run/"run.log").read_bytes()
                status = next((v for k, v in FAILURES.items() if k.encode() in log.lower()), None)
                if status:
                    failures.append(dict(tag=tag, status=status, log_sha256=hashlib.sha256(log).hexdigest()))
    return report(source, rows, failures, partial)


def check(data, partial=False):
    verified = report(data["source"], data["rows"], data["failures"], partial)
    require(data == verified and data["sha256"] == bench.cache.fingerprint(
        {k: v for k, v in data.items() if k != "sha256"}), "report mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="*")
    parser.add_argument("--partial", action="store_true")
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--out", type=Path)
    option.add_argument("--check", type=Path)
    args = parser.parse_args()
    if bool(args.roots) != bool(args.out):
        parser.error("provide roots only with --out")
    data = read(args.check) if args.check else collect(args.roots, args.partial)
    check(data, args.partial)
    if args.out:
        save(args.out, data)
    print(f'Verified {len(data["rows"])}/12 timings, {len(data["pairs"])} complete shapes, '
          f'{len(data["failures"])} failed attempts, SHA256 {data["sha256"]}')
