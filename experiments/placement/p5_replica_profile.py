"""Audit replica sweeps, freeze budgeted masks and independently evaluate them."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from configparser import RawConfigParser
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_replica_measure as bench
import p4_provenance as cache
from ace_compiler.framework import (audit_execution, build, check_device, decode_output,
                                    digest, open_bundle, read, require, run, write)
from ace_compiler.graph import execution_from_result
from ace_compiler.placement import MATRICES, plan_placement
from ace_compiler.requests import normalize_requests


def hardware(path):
    ini = RawConfigParser(interpolation=None)
    ini.optionxform = str
    ini.read(path)
    geometry = dict(bank_groups_per_rank=8, banks_per_rank=32, ranks_per_channel=2,
                    device_bus_width=8, devices_per_rank=4, burst_length=16, tCK=454,
                    tREFI=3900000, tRFC=295000, tRP=14545, pim_granularity="rank",
                    pim_cmd_launch_lat=150000, pim_internal_bw_mult=4.0, pim_quantum_divisor=8)
    door = dict(pim_cacheable_io="true", pim_detail="true", pim_reduction_lanes=16,
                pim_kv_fence=20000, pim_reduction_stage=1000, pim_clwb_lat_per_line=4000)

    def check(section, fields):
        require(all(ini[section][k] == str(v) for k, v in fields.items()), f"wrong {section}")

    for i in range(4):
        check(f"board.memory.mem_ctrl{i}.dram", geometry)
    check("board.cache_hierarchy.pim_doorbell", door)
    check("board.processor.clk_domain", dict(clock=500))
    for i in range(2):
        check(f"board.processor.cores{i}.core", dict(type="BaseO3CPU"))
        check(f"board.cache_hierarchy.l2caches{i}", dict(size=524288))
    return dict(channels=4, geometry=geometry, doorbell=door, clock_ps=500, private_l2_bytes=524288,
                cores=2, precision="BF16 with FP32 accumulation", dram="ddr5_4ch")


def verify(root, bundle, out, request, *, split, task, options):
    """Reconstruct from the simulator captures and immutable completion receipts."""
    cfg, plan, manifest = open_bundle(bundle)
    schedule = bench.SCHEDULE
    raw = bench.workload(split)
    require(cfg == bench.config() and read(request) == raw, "wrong model or inputs")
    pl = plan["placement"]
    expected = plan_placement(cfg, **dict(policy=options["placement"], group_size=2, layer_skew=2,
                                         replica_budget_bytes=options.get("replica_budget_bytes"),
                                         benefits=options.get("benefits")))
    require(pl == expected and manifest["fast_runtime"] and manifest["tail_tiles"], "wrong layout")
    inputs = dict(bundle=digest(bundle/"manifest.json"), workload=digest(request), schedule=schedule,
                  split=split, **task)
    require(cache.reuse(out, inputs, bench.CAPTURE), "missing complete capture")
    report = read(out/"result.json")
    provenance = read(root/"provenance.json")
    require(report["verified"] and report["source"] == "synthetic" and report["engine"] == "gem5"
            and report["policy"] == "cross" and report["simulator_sha256"] == provenance["tools"]["gem5.fast"]
            and manifest["ace_opt_sha256"] == provenance["tools"]["ace-opt"], "wrong build or engine")
    layout = report["memory"]
    required = ("memory_gib", "num_cores", "private_l2", "pim_detail", "pim_quantum_divisor",
                "pim_cacheable_io", "decode_thread", "prefill_slice_layers", "slots", "decode_batch")
    require(all(layout.get(k) == schedule[k] for k in required)
            and layout.get("prefill_threads", 1) == layout.get("tensor_parallel", 1) == 1
            and layout["group_size"] == 2 and layout["replica_masks"] == pl["masks"]
            and layout["replica_bytes"] == pl["replica_bytes"], "wrong deployment")
    oracle = read(out/"oracle.json")
    reqs = normalize_requests(raw, cfg)
    guest = out/"gem5-cross"
    actual = guest/"actual.bin"
    require(oracle["passed"] and oracle["greedy_match"]
            and all(0 <= oracle[k] < 0.01 for k in ("max_abs_logits", "max_abs_kv"))
            and reqs == read(out/"requests.json")
            and digest(actual) == digest(out/"sde-serial/actual.bin")
            == digest(out/"sde-cross/actual.bin") == report["output_sha256"], "numerical mismatch")
    results = decode_output(actual, reqs, cfg, True, None)
    ex = read(guest/"execution.json")
    require(results == report["requests"] and ex == report["execution"], "wrong guest result")
    audit_execution(ex, reqs, results, plan, layout, 0)
    dag = execution_from_result(bundle, out/"result.json")
    require(sum(bool(e.get("dispatch_verified")) for e in dag["epochs"]) == ex["paired_steps"],
            "unverified dispatch")
    dev = check_device(guest, cfg, results, reqs, ex, layout)
    raw_summary = read(guest/"gem5/summary.json")
    ticks = dev["roi_end_tick"]-dev["roi_begin_tick"]
    require(dev == report["device"] and ticks > 0 and raw_summary["roi_us"] == ticks / 1e6
            and raw_summary["guest_metrics"] == ex, "bad ROI or counters")
    counters, detail = dev["channels"], dev["detail_counters"]
    require(ex["chunks"] == 2 and ex["decode_steps"] == 2 and ex["commands"] == 88
            and not any(c["RefreshDeadlineMisses"] for c in counters), "invalid work or refresh")
    metrics = raw_summary["roi_metrics"]
    identity = dict(model=cache.fingerprint(cfg), weights=manifest["sha256"]["weights.bin"],
                    provenance=digest(root/"provenance.json"), schedule=cache.fingerprint(schedule),
                    hardware=hardware(guest/"gem5/config.ini"))
    work = dict(requests=report["requests_sha256"], output=report["output_sha256"],
                events=cache.fingerprint([ex[k] for k in ("events", "layer_ranges", "decode_batches")]),
                matrix_ops=dev["matrix_ops"], pim_macs=dev["pim_macs"], commands=ex["commands"],
                chunks=ex["chunks"], split=split)
    return dict(identity=identity, work=work, masks=pl["masks"], replica_bytes=pl["replica_bytes"],
                receipt=digest(out/"receipt.json"), elf=manifest["sha256"]["ace-gem5"],
                roi_ticks=ticks, dispatch_windows=ex["dispatch_windows"], paired_steps=ex["paired_steps"],
                overlap_ticks=ex["paired_in_flight_ticks"], rank_jobs=dev["rank_jobs"],
                kv_visibility_ticks=detail["pimKvVisibilityTicks"],
                coherence_ticks=dev["ring_counters"]["pimCoherenceTicks"],
                max_quantum_ticks=max(c["MaxQuantumTicks"] for c in counters), refresh_misses=0,
                host_blocks=int(metrics["host_pkts_blocked_by_pim"]),
                host_read_bytes=int(metrics["dram_read_bytes_total"]),
                max_abs_logits=oracle["max_abs_logits"], max_abs_kv=oracle["max_abs_kv"])


def read_sweep(root, layer, mask):
    case = root / f"layer{layer}_mask{mask:03}"
    inputs = dict(provenance=digest(root/"provenance.json"), config=digest(root/"config.json"),
                  options=bench.build_options(layer, mask))
    require(cache.reuse(case/"bundle", inputs, ["manifest.json"]), "missing bundle")
    return verify(root, case/"bundle", case/"train", root/"train.json", split="train",
                  task=dict(layer=layer, mask=mask), options=inputs["options"])


def net_ns(ticks, chunks):
    """Signed ns/chunk, rounding symmetric half ties away from zero."""
    return (1 if ticks >= 0 else -1)*((abs(ticks)+chunks*500)//(chunks*1000))


def _compact(row, identity, work):
    require(row["identity"] == identity and row["work"] == work, "unmatched source, work or output")
    return {k: v for k, v in row.items() if k not in ("identity", "work")}


def fit(rows, layers, budget):
    """Accept only matched training interventions. No holdout or combination may enter."""
    cfg = bench.config()
    require(layers and len(set(layers)) == len(layers)
            and all(type(i) is int and 0 <= i < 4 for i in layers), "invalid layers")
    base_plan = plan_placement(cfg, "shared")
    require(type(budget) is int and 0 <= budget <= base_plan["projection_bytes"], "bad replica budget")
    require(set(rows) == {(l, m) for l in layers for m in (0, *bench.SINGLES)}, "wrong training set")
    baseline = rows[layers[0], 0]
    identity, work = baseline["identity"], baseline["work"]
    require(work["split"] == "train" and work["chunks"] > 0, "expected training inputs")
    signed = [[None]*7 for _ in range(4)]
    benefits = [[0]*7 for _ in range(4)]
    sizes = base_plan["matrix_bytes"]
    byte_scores = [[0]*7 for _ in range(4)]
    training = []
    for l in layers:
        byte_scores[l] = sizes[:]
        base = rows[l, 0]["roi_ticks"]
        for mask in (0, *bench.SINGLES):
            row = rows[l, mask]
            require(row["masks"] == [mask if j == l else 0 for j in range(4)]
                    and row["replica_bytes"] == (sizes[mask.bit_length()-1] if mask else 0)
                    and row["roi_ticks"] > 0 and row["refresh_misses"] == 0, "wrong intervention")
            training.append(dict(layer=l, mask=mask, **_compact(row, identity, work)))
            if mask:
                j = mask.bit_length()-1
                signed[l][j] = net_ns(base-row["roi_ticks"], work["chunks"])
                benefits[l][j] = max(0, signed[l][j])

    def select(scores):
        p = plan_placement(cfg, "selective", budget, scores, group_size=2, layer_skew=2)
        return dict(masks=p["masks"], replica_bytes=p["replica_bytes"])

    return dict(version=1, identity=identity, work=work, layers=layers, schedule=bench.SCHEDULE,
                budget_bytes=budget, matrix_order=list(MATRICES), signed_ns_per_chunk=signed,
                benefits=benefits, measured=select(benefits), byte_control=select(byte_scores),
                training=training)


def freeze(root, layers, budget):
    require(read(root/"config.json") == bench.config(), "unexpected model")
    meta = read(root/"provenance.json")
    require(meta["runner"] == "p5_replica_measure.py" and
            meta["files"]["experiments/placement/p5_replica_measure.py"] == digest(Path(bench.__file__)),
            "wrong measurement source")
    rows = {(l, m): read_sweep(root, l, m) for l in layers for m in (0, *bench.SINGLES)}
    data = fit(rows, layers, budget)
    data.update(revision=meta["revision"], tools=meta["tools"], dirty=meta["dirty"])
    return data


def options_for(profile, label):
    if label == "baseline" or profile[label]["replica_bytes"] == 0:
        return bench.build_options(0, 0)
    scores = profile["benefits"]
    if label == "byte_control":
        sizes = plan_placement(bench.config(), "shared")["matrix_bytes"]
        scores = [sizes if i in profile["layers"] else [0]*7 for i in range(4)]
    return dict(bench.build_options(0, 1), benefits=scores, replica_budget_bytes=profile["budget_bytes"])


def run_combo(root, folder, profile, label, replay):
    options = options_for(profile, label)
    package = folder / label / "bundle"
    key = dict(profile=cache.fingerprint(profile), options=options, driver=digest(Path(__file__)))
    if not cache.reuse(package, key, ["manifest.json"]):
        require(not replay, "missing validation bundle")
        build(root/"config.json", None, package, **options)
        cache.finish(package, key, ["manifest.json"])
    rows = {}
    for split in ("train", "holdout"):
        out = package.parent / split
        request = folder / f"{split}.json"
        task = dict(profile=key["profile"], label=label)
        inputs = dict(bundle=digest(package/"manifest.json"), workload=digest(request),
                      schedule=bench.SCHEDULE, split=split, **task)
        if not cache.reuse(out, inputs, bench.CAPTURE):
            require(not replay, "missing validation capture")
            run(package, request, out, **bench.SCHEDULE)
            cache.finish(out, inputs, bench.CAPTURE)
        rows[split] = verify(root, package, out, request, split=split, task=task, options=options)
        print(label, split, rows[split]["roi_ticks"], flush=True)
    return rows


def compare(profile, base, row):
    values = [profile["signed_ns_per_chunk"][i][j] for i, mask in enumerate(row["masks"])
              for j in range(7) if mask & (1 << j)]
    require(None not in values, "unobserved matrix in combination")
    actual = (base["roi_ticks"] - row["roi_ticks"]) / (1000 * base["work"]["chunks"])
    return dict(**_compact(row, profile["identity"], base["work"]),
                predicted_ns_per_chunk=sum(values), observed_ns_per_chunk=actual,
                residual_ns_per_chunk=actual-sum(values),
                speedup=base["roi_ticks"]/row["roi_ticks"])


def validate(profile, observations):
    result = dict(profile=cache.fingerprint(profile), splits={})
    for split in ("train", "holdout"):
        base = observations["baseline"][split]
        work = base["work"]
        require(work["split"] == split and not any(base["masks"]), "wrong control")
        if split == "train":
            require(work == profile["work"], "training work mismatch")
        else:
            require(work["requests"] != profile["work"]["requests"], "holdout overlaps training")
        data = dict(work=work, baseline=_compact(base, profile["identity"], work))
        for label in ("measured", "byte_control"):
            row = observations[label][split]
            require(row["masks"] == profile[label]["masks"]
                    and row["replica_bytes"] == profile[label]["replica_bytes"] <= profile["budget_bytes"],
                    "wrong budget or mask")
            data[label] = compare(profile, base, row)
        result["splits"][split] = data
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("fit", "validate", "recheck"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layers", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--budget-bytes", type=int, default=36864)
    ap.add_argument("--controls", action="store_true",
                    help="check predeclared mask 6 and 24 probes of layer 1 after fitting")
    args = ap.parse_args()
    folder = args.out
    if args.action == "fit":
        profile = freeze(args.root, args.layers, args.budget_bytes)
        folder.mkdir(parents=True)
        write(folder/"profile.json", profile)
        write(folder/"benefits.json", profile["benefits"])
        write(folder/"config.json", bench.config())
        print("Frozen mask", profile["measured"], "byte control", profile["byte_control"])
        return
    replay = args.action == "recheck"
    profile = read(folder/"profile.json")
    require(profile == freeze(args.root, profile["layers"], profile["budget_bytes"])
            and read(folder/"benefits.json") == profile["benefits"]
            and read(folder/"config.json") == bench.config(), "changed frozen profile")
    if not replay:
        meta = read(args.root/"provenance.json")
        paths = {"ace-opt": cache.OPT, "gem5.fast": cache.GEM5, "se": cache.SE,
                 "gcc": Path(shutil.which("gcc")), "mlir-translate": Path(os.environ["ACE_MLIR_TRANSLATE"]),
                 "llc": Path(os.environ["ACE_LLC"])}
        require(meta["tools"] == {k: digest(v) for k, v in paths.items()}, "changed toolchain")
        for p, h in meta["files"].items():
            require(digest(bench.ROOT/p) == h, f"changed measurement source {p}")
        for split in ("train", "holdout"):
            path = folder / f"{split}.json"
            if path.exists():
                require(read(path) == bench.workload(split), "changed validation input")
            else:
                write(path, bench.workload(split))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {label: pool.submit(run_combo, args.root, folder, profile, label, replay)
                for label in ("baseline", "measured", "byte_control")}
        output = validate(profile, {key: job.result() for key, job in jobs.items()})
    if args.controls:
        base = read_sweep(args.root, 1, 0)
        output["fixed_train_probes"] = [compare(profile, base, read_sweep(args.root, 1, mask))
                                         for mask in (6, 24)]
    dest = folder / "validation.json"
    if dest.exists() or replay:
        require(read(dest) == output, "validation drift")
    else:
        write(dest, output)
    print("Verified retained training and validation sets")


if __name__ == "__main__":
    main()
