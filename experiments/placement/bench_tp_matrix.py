"""Compare Prefill grids, placements and layer cadence on identical request streams.

Default mode writes a plan only. The zero-weight fixture exercises addresses and
scheduling. For functional checks use --weights synthetic on a small model.
"""
import argparse
import configparser
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import (MAX_TICKS, build, digest, prepare_batch, read,
                                    require, write)
from ace_compiler.placement import plan_placement
from ace_compiler.prefill import execution_grid
from ace_compiler.replay import read_arrivals, replay
from ace_compiler.weights import normalize_config

GRIDS = ("4x1", "1x4", "2x2", "2x4")
PLACES = ("shared", "g4", "half", "selective")


def options(cfg, name):
    if name == "shared":
        return dict(placement="shared")
    layers = cfg["num_hidden_layers"]
    group = 4 if name == "g4" else layers // 2
    require(0 < group < layers, f"{name} needs more layers to span both channel pools")
    result = dict(placement="staggered", group_size=group, layer_skew=group)
    if name == "selective":
        budget = plan_placement(cfg, "shared")["projection_bytes"] // 8
        result.update(placement="selective", replica_budget_bytes=budget)
    return result


def plan_matrix(args, cfg, requests):
    # A cancellation, EOS or staggered admission can change the amount of work
    # with execution speed. Use replay directly for those serving experiments.
    require(all(r["arrival_ns"] == 0 and r["eos_token"] is None and
                r["cancel_ns"] is None for r in requests),
            "fixed-work traces require simultaneous arrivals at 0 and no EOS or cancellation")
    for values in (args.grids, args.placements, args.slices, args.attention_orders):
        require(len(values) == len(set(values)), "duplicate matrix axis value")
    require("4x1" in args.grids or args.attention_orders == ["fused"],
            "contiguous and zigzag require the 4x1 grid")
    require(0 < args.decode_batch <= args.slots <= len(requests), "invalid slots or Decode batch")
    layers = cfg["num_hidden_layers"]
    cases, bundles = [], {}
    for name, grid, k in product(args.placements, args.grids, args.slices):
        m, tp = map(int, grid.split("x"))
        # The lengths of paths passed through gem5 SE can affect startup.
        key = f"{name:_<9}-t{tp}"
        if key not in bundles:
            kw = options(cfg, name)
            placement = plan_placement(cfg, kw["placement"],
                                       **{n: v for n, v in kw.items() if n != "placement"})
            bundles[key] = dict(build=dict(**kw, tensor_parallel=tp), placement=placement)
        p = bundles[key]["placement"]
        layout = prepare_batch(cfg, requests, args.slots, False, args.decode_batch, args.memory_gib,
                               placement=p, fast_runtime=True, prefill_slice_layers=k,
                               tensor_parallel=tp, prefill_threads=m*tp)
        orders = args.attention_orders if grid == "4x1" else ["fused"]
        for order, policy in product(orders, ("serial", "cross")):
            cases.append(dict(grid=grid, placement=name, bundle=key, attention_order=order,
                              prefill_threads=m*tp, tensor_parallel=tp, num_cores=m*tp+1,
                              prefill_slice_layers=k, slices_per_chunk=1 + (layers-1)//(k or layers),
                              eligible_cross_slices=sum(start + p.get("layer_skew", 0) < layers
                                                       for start in range(0, layers, k or layers)),
                              group_size=p.get("group_size", 1), layer_skew=p.get("layer_skew", 0),
                              prefill_workspace_bytes=layout["prefill_workspace_bytes"],
                              replica_bytes=p["replica_bytes"], host_estimate_bytes=layout["host_estimate_bytes"],
                              policy=policy, path=f"runs/{len(cases):04d}"))
    return dict(engine=args.engine, weights=args.weights, timing_only=args.weights == "zero",
                memory_gib=args.memory_gib, slots=args.slots, decode_batch=args.decode_batch,
                bundles=bundles, cases=cases)


def roi_traffic(text):
    # Host traffic includes all reads and writes in the timed replay, even
    # instructions and activations. Read only the first (WORKEND) dump.
    body = text.partition("---------- Begin Simulation Statistics ----------")[2]
    roi, marker, _ = body.partition("---------- End Simulation Statistics")
    require(marker, "missing complete gem5 ROI")
    counters = {}
    pattern = (r"^board\.memory\.mem_ctrl(\d+)\.dram\."
               r"(bytesRead::total|bytesWritten::total|hostPktsBlockedByPim|busUtil)\s+(\S+)")
    for ch, name, value in re.findall(pattern, roi, re.M):
        counters[int(ch), name] = float(value) if name == "busUtil" else int(value)
    require(set(counters) == {(ch, name) for ch in range(4) for name in
                              ("bytesRead::total", "bytesWritten::total", "hostPktsBlockedByPim", "busUtil")},
            "missing DDR5 channel counters")
    util = [counters[ch, "busUtil"] for ch in range(4)]
    return dict(bus_util_pct_per_channel=util, bus_util_pct_mean=sum(util)/4,
                host_blk=sum(counters[ch, "hostPktsBlockedByPim"] for ch in range(4)),
                dram_read_bytes=sum(counters[ch, "bytesRead::total"] for ch in range(4)),
                dram_write_bytes=sum(counters[ch, "bytesWritten::total"] for ch in range(4)))


def measurements(report, sim):
    device = report["device"]
    summary = read(sim / "summary.json")
    require(summary["private_l2"] and summary["pim_cacheable_io"] and
            summary["num_cores"] == report["memory"]["num_cores"] and
            summary["pim_quantum_divisor"] == 8, "gem5 configuration differs from plan")
    config = configparser.ConfigParser(interpolation=None)
    config.read(sim / "config.ini")
    dram = config["board.memory.mem_ctrl0.dram"]
    settings = {name: dram[name] for name in (
        "ranks_per_channel", "banks_per_rank", "bank_groups_per_rank", "pim_granularity",
        "pim_cmd_launch_lat", "pim_internal_bw_mult", "pim_quantum_divisor")}
    settings.update(device["detail_parameters"])
    settings.update(dram=summary["dram"], pim_cacheable_io=True, private_l2=True,
                    precision="BF16/FP32", channels=4)
    return dict(roi_ticks=device["roi_end_tick"]-device["roi_begin_tick"],
                simulator_sha256=report["simulator_sha256"], hardware=settings,
                matrix_ops=device["matrix_ops"], rank_jobs=device["rank_jobs"],
                max_quantum_ticks=max(ch["MaxQuantumTicks"] for ch in device["channels"]),
                kv_visibility_ticks=device["detail_counters"]["pimKvVisibilityTicks"],
                coherence_ticks=device["ring_counters"]["pimCoherenceTicks"],
                overlap_ticks=device["ring_counters"]["pimPrefillOverlapTicks"],
                ttft_ns=report["metrics"]["ttft_ns"], tpot_ns=report["metrics"]["tpot_ns"],
                output_tokens_per_s=report["metrics"]["output_tokens_per_s"],
                **roi_traffic((sim / "stats.txt").read_text()))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def logical_work(report):
    """Reconstruct active grids from the observed rows, including small tails."""
    g = report["execution"]
    grids = {}
    partial_bytes = 0
    for (_, pre, _, rows), (lo, hi) in zip(g["events"], g["layer_ranges"], strict=True):
        if pre:
            work = execution_grid(report["memory"], rows, hi-lo)
            key = work["active_grid"]
            grids[key] = grids.get(key, 0) + hi-lo
            partial_bytes += work["partial_write_bytes"]
    require(sum(grids.values()) == g["prefill_layers"], "unaccounted Prefill work")
    return dict(layers_by_grid=grids, logical_partial_write_bytes=partial_bytes)


def execute(args, cfg, plan, trace):
    rows = []
    zero = plan["timing_only"]
    checked = set()
    weights_hash = None
    for case in plan["cases"]:
        key = case["bundle"]
        spec = plan["bundles"][key]
        bundle = (args.reuse_bundles or args.out / "bundles") / key
        if key not in checked:
            if not args.reuse_bundles:
                build(args.config, None, bundle, fast_runtime=True, tail_tiles=True,
                      skip_weights=zero, **spec["build"])
            # replay() also checks every bundle digest and re-solves placement.
            manifest = read(bundle / "manifest.json")
            require(read(bundle / "config.json") == cfg and
                    read(bundle / "plan.json")["placement"] == spec["placement"] and
                    manifest.get("tensor_parallel", 1) == case["tensor_parallel"] and
                    manifest.get("timing_only", False) == zero and
                    manifest["source"] == ("zero-timing" if zero else "synthetic")
                    and manifest.get("fast_runtime") and manifest.get("tail_tiles"),
                    f"bundle mismatch for {key}")
            weights_hash = weights_hash or manifest["sha256"]["weights.bin"]
            require(weights_hash == manifest["sha256"]["weights.bin"], "inconsistent weights")
            checked.add(key)
        out = args.out / case["path"]
        timed = args.engine == "gem5"
        report = replay(bundle, trace, out, policy=case["policy"], engine=args.engine,
                        memory_gib=args.memory_gib, slots=args.slots, decode_batch=args.decode_batch,
                        prefill_threads=case["prefill_threads"], decode_thread=True,
                        attention_order=case["attention_order"],
                        prefill_slice_layers=case["prefill_slice_layers"], fast_zero_weights=zero,
                        num_cores=case["num_cores"], private_l2=True, max_ticks=args.max_ticks,
                        stable_argv=True, pim_detail=timed, pim_quantum_divisor=8, pim_cacheable_io=True)
        g = report["execution"]
        row = dict(**case, **logical_work(report), engine=args.engine, timing_only=zero,
                   bundle_sha256=report["bundle_sha256"], requests_sha256=report["requests_sha256"],
                   token_hash=fingerprint([(r["id"], r["token_ids"]) for r in report["requests"]]),
                   schedule_hash=fingerprint([g["events"], g["decode_batches"], g["layer_ranges"]]),
                   decode_batches=sum(bool(b) for b in g["decode_batches"]),
                   **{k: g[k] for k in ("prefill_layers", "decode_steps", "paired_steps",
                                        "paired_decode_steps", "peak_decode_batch", "commands")})
        if timed:
            row.update(measurements(report, out / f"gem5-{case['policy']}/gem5"))
        if case["policy"] == "cross":
            serial = rows[-1]
            for field in ("attention_order", "bundle_sha256", "requests_sha256", "token_hash", "schedule_hash",
                          "simulator_sha256", "hardware", "matrix_ops"):
                require(row.get(field) == serial.get(field), f"serial/cross mismatch in {field}")
            if timed:
                row["serial_over_cross"] = serial["roi_ticks"] / row["roi_ticks"]
        rows.append(row)
        write(args.out / "summary.json", rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="new output directory")
    ap.add_argument("--engine", choices=("plan", "sde", "gem5"), default="plan")
    ap.add_argument("--weights", choices=("zero", "synthetic"), default="zero")
    ap.add_argument("--config", type=Path, default=ROOT / "models/qwen2.5-7b.json")
    ap.add_argument("--reuse-bundles", type=Path)
    ap.add_argument("--trace", type=Path, help="timed replay JSON, all arrival_ns=0")
    ap.add_argument("--memory-gib", type=int, default=32)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--decode-batch", type=int, default=1)
    ap.add_argument("--grids", nargs="+", choices=GRIDS, default=GRIDS)
    ap.add_argument("--attention-orders", nargs="+", choices=("fused", "contiguous", "zigzag"),
                    default=["fused"], help="4x1 ablations only, tensor grids always use fused")
    ap.add_argument("--placements", nargs="+", choices=PLACES, default=PLACES)
    ap.add_argument("--slices", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--max-ticks", type=int, default=MAX_TICKS)
    args = ap.parse_args(argv)
    cfg = normalize_config(read(args.config))
    args.out.mkdir(parents=True)
    trace = args.out / "trace.json"
    write(trace, read(args.trace) if args.trace else [
        dict(id=i, arrival_ns=0, prompt=[(i+j) % cfg["vocab_size"] for j in range(64)],
             max_new_tokens=n) for i, n in ((1, 9), (2, 1))])
    plan = plan_matrix(args, cfg, read_arrivals(trace, cfg))
    plan.update(config=cfg, trace_sha256=digest(trace))
    write(args.out / "matrix.json", plan)
    print(f"Planned {len(plan['cases'])} cases, {len(plan['bundles'])} bundles in {args.out}")
    if args.engine != "plan":
        execute(args, cfg, plan, trace)


if __name__ == "__main__":
    main()
