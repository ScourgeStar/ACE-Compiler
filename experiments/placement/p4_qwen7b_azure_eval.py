"""P4 v2 analytical projection for Qwen2.5-7B.

Two-layer O3 timing inputs are scaled to 28 layers. No row of this output
is a measured 28-layer run. See P4_PROJECTION.md for the approximation
boundaries, optional timing inputs and the meaning of the control cases.
"""
import argparse
from bisect import bisect_left
from functools import lru_cache
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments" / "placement"
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(HERE))
from ace_compiler import deployment, dispatch, framework, prefill
from ace_compiler.framework import digest, read
from ace_compiler.placement import plan_placement
from ace_compiler.weights import normalize_config
import p3_qwen7b_azure_sim as p3

LAYERS_7B = p3.LAYERS_7B
SCALE = p3.SCALE_2L_TO_28L
SEC = SCALE * 1e-6
GB = SCALE * (1 << 20) / 1e9
# Each DDR5-4400 subchannel carries 32 bits per transfer. Peak, not sustained.
GBPS_PER_CHANNEL = 4.4 * 4
PROFILES = [
    # capacity, name, bandwidth multiplier, DRAM W/GiB, PIM W/ch, channel multiplier,
    # DRAM cost/GiB, PIM cost/ch
    (24, "ddr5_4ch", 1.00, 0.35, 1.2, 1, 5.0, 4.0),
    (32, "ddr5_4ch", 1.00, 0.35, 1.2, 1, 5.0, 4.0),
    (32, "lpddr5x_8ch", 1.45, 0.22, 0.8, 2, 5.5, 3.5),
]
WORKLOADS = {
    "azure_code": ([0.008, 0.016, 0.024, 0.032], 120.0, 0.500),
    "azure_conv": ([0.014, 0.024, 0.036, 0.048], 60.0, 0.400),
}


def _metric(row, field):
    value = row.get(field, row.get(field.replace("_mib", "_mb")))
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {field} in {row.get('tag')}")
    return value


def _cost(row):
    seconds = _metric(row, "roi_2l_us") * SEC
    if seconds <= 0:
        raise ValueError("expected a positive ROI")
    return (seconds, _metric(row, "dram_rd_mib") * GB, _metric(row, "pim_burst_mib") * GB)


def _index(rows, *, extra=False):
    """Index single-batch measurements. Only pair modes from the same source."""
    pre, dec, pairs = {}, {}, {}
    for r in rows:
        if r.get("attn_order", "fused") != "fused" or r.get("dec_batches", 1) != 1:
            continue
        mode, grid, place = r["mode"], r["grid"], r["placement"]
        m, pos, b, kv = r["m"], r["pos_offset"], r["b"], r["s_kv"]
        if (any(type(n) is not int for n in (m, pos, b, kv)) or m not in (16, 32, 64)
                or pos < 0 or kv < 0 or not 1 <= b <= 4
                or grid not in ("1x1", "4x1", "2x2", "1x4", "2x4")
                or place not in ("shared", "full", "staggered")):
            raise ValueError(f"invalid calibration shape in {r.get('tag')}")
        if mode == "prefill":
            table, key = pre, (place, grid, m, pos)
        elif mode == "decode":
            table, key = dec, ("shared" if place == "shared" else "full", b, kv)
        elif mode in ("serial", "cross"):
            table = pairs.setdefault((place, grid, m, pos, b, kv), {})
            key = mode
        else:
            raise ValueError(f"unsupported mode {mode}")
        if key in table:
            raise ValueError(f"duplicate calibration point {r.get('tag')}")
        table[key] = _cost(r)
    if extra and not (pre or dec or pairs):
        raise ValueError("empty single-batch calibration set")
    for key, pair in pairs.items():
        if set(pair) != {"serial", "cross"}:
            raise ValueError(f"need matching serial and cross for {key}")
    return pre, dec, pairs


def _curves(points):
    """Group tuples by outer bucket and keep an ordered interpolation axis."""
    return {str(n): sorted((x, *cost) for (k, x), cost in points.items() if k == n)
            for n in sorted({k for k, _ in points})}


def _lookup(curve, x):
    """Piecewise linear over context, flat below the smallest observation."""
    i = bisect_left(curve, x, key=lambda p: p[0])
    if i == 0 or len(curve) == 1:
        return curve[0][1:]
    if i == len(curve):
        i -= 1
    a, b = curve[i-1], curve[i]
    t = (x - a[0]) / (b[0] - a[0])
    # Do not propagate a negative last slope into unmeasured long contexts.
    if t > 1:
        return tuple(v + max(0, v - u) * (t - 1) for u, v in zip(a[1:], b[1:]))
    return tuple(u + (v - u) * t for u, v in zip(a[1:], b[1:]))


def _nearest(values, query):
    # Use the larger available batch on ties. No unobserved small-B discount.
    return min(values, key=lambda n: (abs(int(n)-query), -int(n)))


def _decode(curves, b, kv):
    return _lookup(curves[_nearest(curves, b)], kv)


def _plans(cfg):
    size = plan_placement(cfg, "shared")["projection_bytes"]
    return {
        **{mode: plan_placement(cfg, mode) for mode in ("cpu", "cpu_ace", "shared", "full")},
        "g_half": plan_placement(cfg, "staggered", group_size="half", layer_skew=14),
        "g4": plan_placement(cfg, "staggered", group_size=4, layer_skew=4),
        **{f"selective_{100/divisor:g}": plan_placement(
            cfg, "selective", size // divisor, group_size="half", layer_skew=14)
            for divisor in (16, 8, 4)},
    }


def build_p4_calibration(p3_path: Path, base_path: Path, opt_path: Path, calibration_path=None):
    cfg = normalize_config(read(p3.QWEN7B_CFG_PATH))
    plans = _plans(cfg)
    rows = read(p3_path)
    old = {r["tag"]: r for r in rows}
    base, opt = _index(read(base_path)), _index(read(opt_path))
    if calibration_path:
        extra = _index(read(calibration_path), extra=True)
        for current, added in zip(opt, extra):
            current.update(added)
    # The P3 2-channel standalone Decode measurements have placement=staggered.
    dec = {("full" if r["placement"] == "staggered" else r["placement"], r["b"], r["s_kv"]):
           _cost(r) for r in rows if r["mode"] == "decode"}
    systems = {}

    def add(key, grid, placement, k, policy="cross", *, baseline=False):
        pre, dr, pairs = base if baseline else opt
        groups, tp = map(int, grid.split("x"))
        plan = plans[placement]
        isolated = plan["policy"] in ("full", "selective", "staggered")
        colored = plan["policy"] in ("selective", "staggered")
        cpu = placement in ("cpu", "cpu_ace")
        pref_place = "staggered" if colored else "full" if isolated else "shared"
        dec_place = "full" if isolated else placement
        decode = _curves({(b, kv): v for (place, b, kv), v in {**dec, **dr}.items()
                          if place == dec_place})
        pref = {(m, pos): v[:2] for (place, g, m, pos), v in pre.items()
                if place == pref_place and g == grid}
        # With M16 only one row group can run. Use the active grid's standalone
        # cost if available. This proxy gives no overlap credit to an 8P pair.
        tail_proxy = []
        if groups > 1:
            for (place, g, m, pos), v in pre.items():
                if (place == pref_place and g == f"1x{tp}" and m == 16
                        and (m, pos) not in pref):
                    pref[m, pos] = v[:2]
                    tail_proxy.append(dict(m=m, pos=pos, active_grid=g))
        anchors = []
        if grid == "4x1" and baseline:
            pref[64, 0] = _cost(old["pre_m64_4p_shared"])[:2]
            pref[16, 0] = _cost(old["pre_m16_1p_shared"])[:2]
            pairs = {("shared", grid, 64, 0, 4, 128):
                     {p: _cost(old[f"pair_m64_5c_shared_4ch_{p}"]) for p in ("serial", "cross")}}
        for (place, g, m, pos, b, kv), both in sorted(pairs.items()):
            if cpu or place != pref_place or g != grid:
                continue
            d_time, d_read, _ = _decode(decode, b, kv)
            serial_time, serial_read, _ = both["serial"]
            if isolated and (m, pos) not in pref:
                if serial_time <= d_time or serial_read <= d_read:
                    raise ValueError("invalid isolated serial-minus-decode calibration")
                pref[m, pos] = serial_time - d_time, serial_read - d_read
            # The two-layer staggered microbenchmark has one of two D layers
            # available to overlap. Apply this efficiency only to legal windows.
            possible = min(serial_time - d_time, d_time) * (0.5 if colored else 1.0)
            if possible <= 0:
                raise ValueError("serial calibration must include Prefill")
            eff = min(1.0, (serial_time - both["cross"][0]) / possible)
            anchors.append((m, pos, b, kv, eff))

        # Reuse the full 4P context increment only as a labeled fallback.
        # No assumed 2x attention speedup or borrowed overlap for 8P.
        slope = max(0.0, pre["shared", "1x4", 64, 512][0] - pre["shared", "1x4", 64, 0][0]) / 512
        systems[key] = dict(
            label=f"{'Base' if baseline else 'Opt'} {grid} {placement} K={k} {policy}",
            placement=placement, policy=policy, slice_k=k, grid=grid, tensor_parallel=tp,
            prefill_threads=groups * tp, cores=groups * tp + int(not cpu),
            pim_channels=0 if cpu else 2 if placement == "full" else 4,
            host_channels=2 if isolated else 4, weight_ratio=1+plan["replica_bytes"]/plan["projection_bytes"],
            projection_bytes=plan["projection_bytes"], replica_bytes=plan["replica_bytes"],
            replica_masks=plan["masks"], group_size=plan.get("group_size", 0),
            prefill=_curves(pref), decode=decode, overlap=anchors, fallback_slope=slope,
            active_grid_tail_proxy=tail_proxy,
            overlap_source=("disabled" if policy == "serial" else
                            "no matching pair, zero credit" if not anchors else
                            "G-half proxy, legal windows only" if colored else "matched grid single-batch"),
        )

    add("cpu_avx512_4x1", "4x1", "cpu", 0, "serial", baseline=True)
    add("cpu_avx512_1x4_opt", "1x4", "cpu", 0, "serial")
    add("cpu_ace16_1x4_opt", "1x4", "cpu_ace", 0, "serial")
    add("p3_4x1_k0", "4x1", "shared", 0, baseline=True)
    add("p4_opt_4x1_k0_ser", "4x1", "shared", 0, "serial")
    add("p4_base_1x4_k4", "1x4", "shared", 4, baseline=True)
    for suffix, policy in (("ser", "serial"), ("crs", "cross")):
        for k in (0, 4):
            add(f"p4_opt_1x4_k{k}_{suffix}", "1x4", "shared", k, policy)
        add(f"p4_opt_2x4_k4_{suffix}", "2x4", "shared", 4, policy)
        for name, place in (("ghalf", "g_half"), ("g4", "g4"), ("full", "full"),
                            ("sel625", "selective_6.25"), ("sel125", "selective_12.5"),
                            ("sel25", "selective_25")):
            add(f"p4_opt_{name}_k4_{suffix}", "1x4", place, 4, policy)
    return systems


class Projection:
    """Per-run hooks shared with P3's queue. Units are seconds and decimal GB."""

    def __init__(self, system, bw_scale=1.0):
        self.s = system
        self.bw = bw_scale
        self.projection_gb = system["projection_bytes"] / 1e9
        self.groups = system["prefill_threads"] // system["tensor_parallel"]
        self.curves = {int(m): list(curve) for m, curve in system["prefill"].items()}
        self._fill_tails()
        self.saved_s = 0.0
        self.plan = None
        if gs := system["group_size"]:
            self.plan = dict(layers=LAYERS_7B, layer_channels=[
                12 if i // gs % 2 else 3 for i in range(LAYERS_7B)],
                placement=dict(masks=system["replica_masks"]))
        self.windows = {}
        width = system["slice_k"] or LAYERS_7B
        for begin in range(0, LAYERS_7B, width):
            end = min(LAYERS_7B, begin + width)
            windows = (dispatch.pool_windows(self.plan, begin, end) if self.plan else
                       [(begin, end, 0, LAYERS_7B)])
            self.windows[begin, end] = [
                ((p1-p0)/(end-begin), (d1-d0)/LAYERS_7B) for p0, p1, d0, d1 in windows
                if p1 > p0 and d1 > d0]
        self.prefill = lru_cache(maxsize=1024)(self.prefill)
        self.decode = lru_cache(maxsize=16384)(self.decode)

    def _fill_tails(self):
        """Insert only missing zero-context buckets. Observations take precedence."""
        cap = GBPS_PER_CHANNEL * self.s["host_channels"]
        for m in (32, 16):
            curve = self.curves.setdefault(m, [])
            if curve and curve[0][0] == 0:
                continue
            hi = 2 * m
            _, t_hi, gb_hi = self.curves[hi][0]
            lo = self.curves.get(16)
            if m == 32 and lo and lo[0][0] == 0:
                # Both endpoints are known, e.g. P3 M16 on one active row
                # group and M64 on four. Keep the estimate between anchors.
                _, t_lo, gb_lo = lo[0]
                t0, gb0 = (2*t_lo+t_hi)/3, (2*gb_lo+gb_hi)/3
            else:
                # One complete stream per active row group. Scale only
                # residual traffic and work above the stream-time floor.
                fixed = self.projection_gb * min(self.groups, m // 16)
                fixed_hi = self.projection_gb * min(self.groups, hi // 16)
                gb0 = fixed + max(0, gb_hi - fixed_hi) / 2
                t0 = fixed / cap + max(0, t_hi - fixed_hi / cap) / 2
            curve.insert(0, (0, t0, gb0))

    def prefill(self, rows, pos):
        if not 1 <= rows <= 64 or pos < 0:
            raise ValueError("invalid Prefill chunk")
        m = 16 if rows <= 16 else 32 if rows <= 32 else 64
        n = m / 64
        streams = min(self.groups, m // 16)
        fixed = self.projection_gb * streams
        curve = self.curves[m]
        seconds, rd = _lookup(curve, pos)
        if len(curve) == 1:
            seconds += self.s["fallback_slope"] * pos * n
        # A bandwidth sensitivity may accelerate host read time. Keep the
        # remaining ACE/attention work unchanged.
        rd = max(fixed, rd)
        host_time = min(seconds, rd / (GBPS_PER_CHANNEL * self.s["host_channels"]))
        return seconds - host_time + host_time / self.bw, rd

    def decode(self, batch, kv_sum):
        # The queue's KV length includes the new token. In the driver
        # s_kv denotes the input position, before this token is appended.
        seconds, host, pim = _decode(self.s["decode"], batch, kv_sum / batch - 1)
        if self.s["pim_channels"]:
            # 4x rank-internal bandwidth per active channel pair or quartet.
            channels = self.s["host_channels"]
            memory = (host + pim / 4) / (GBPS_PER_CHANNEL * channels)
        else:
            memory = host / (GBPS_PER_CHANNEL * self.s["host_channels"])
        memory = min(seconds, memory)
        return seconds - memory + memory / self.bw, host, pim

    def overlap(self, begin, end, t_pre, t_dec, rows, pos, batch, kv_sum):
        windows = self.windows[begin, end]
        if not windows or not self.s["overlap"]:
            return bool(windows), 0.0
        m = 16 if rows <= 16 else 32 if rows <= 32 else 64
        # Nearest single-batch shape, never a maximum over db=1,2,4.
        eff = min(self.s["overlap"], key=lambda x: (
            abs(x[0]-m), abs(x[1]-pos), abs(x[2]-batch), -x[2], abs(x[3] + 1 - kv_sum/batch)))[4]
        saved = eff * sum(min(t_pre * p, t_dec * d) for p, d in windows)
        self.saved_s += saved
        return True, saved


def simulate_with_pos_slope(trace_rows, scfg, *, slots, mem_gib=32, bw_scale=1.0,
                            dram_w_per_gib=0.35, pim_w_per_ch=1.2, pim_ch_mult=1,
                            offered_rps=0.024, ttft_slo_s=60, tpot_slo_s=0.400,
                            decode_batch=4, events=None):
    if not all(math.isfinite(x) and x > 0 for x in
               (offered_rps, bw_scale, ttft_slo_s, tpot_slo_s)):
        raise ValueError("bandwidth, offered load and SLOs must be finite and positive")
    model = Projection(scfg, bw_scale)
    result = p3.simulate_trace(
        trace_rows, scfg, slots=slots, mem_gib=mem_gib, bw_scale=bw_scale,
        dram_w_per_gib=dram_w_per_gib, pim_w_per_ch=pim_w_per_ch, pim_ch_mult=pim_ch_mult,
        offered_rps=offered_rps, ttft_slo_s=ttft_slo_s, tpot_slo_s=tpot_slo_s,
        decode_batch=decode_batch, prefill_slice_layers=scfg["slice_k"], cost_model=model,
        events=events)
    model.prefill.cache_clear()
    model.decode.cache_clear()
    result.update(saved_s=model.saved_s, ttft_slo_s=ttft_slo_s, tpot_slo_s=tpot_slo_s)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p3-json", type=Path, default=HERE / "p3_qwen7b_summary.json")
    ap.add_argument("--base-json", type=Path, default=HERE / "p4_7b_tp_baseline.json")
    ap.add_argument("--opt-json", type=Path, default=HERE / "p4_7b_tp_opt.json")
    ap.add_argument("--calibration-json", type=Path, help="Additional P4 optimized two-layer timing rows")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-reqs", type=int, default=200)
    ap.add_argument("--decode-batch", type=int, choices=(1, 2, 3, 4), default=4)
    args = ap.parse_args(argv)
    if args.max_reqs <= 0:
        ap.error("expected --max-reqs > 0")
    inputs = (HERE / "p4_qwen7b_azure_eval.json", args.p3_json, args.opt_json, args.base_json,
              args.calibration_json)
    if any(p and args.out.resolve() == p.resolve() for p in inputs):
        ap.error("choose a fresh path to preserve the original P4 archive and timing inputs")

    cfg = normalize_config(read(p3.QWEN7B_CFG_PATH))
    cal = build_p4_calibration(args.p3_json, args.base_json, args.opt_json, args.calibration_json)
    plans = _plans(cfg)
    caps = {}
    for key, scfg in cal.items():
        caps[key] = {mem: deployment.slot_capacity(
            cfg, plans[scfg["placement"]], mem, p3.KV_ROWS, generation=p3.PLAN_GENERATE,
            decode_batch=args.decode_batch, prefill_threads=scfg["prefill_threads"],
            tensor_parallel=scfg["tensor_parallel"], prefill_slice_layers=scfg["slice_k"])
            for mem in (24, 32, 64)}

    rows, clipping = [], {}
    for tname, (rates, ttft_slo, tpot_slo) in WORKLOADS.items():
        path = ROOT / f"experiments/traces/AzureLLMInferenceTrace_{tname[6:]}.csv"
        clipping[tname] = dict(source_sha256=digest(path))
        trows = p3.load_azure_trace(path, args.max_reqs, clipping=clipping[tname])
        for mem, dram, bw, dw, pw, pm, dc, pc in PROFILES:
            for key, scfg in cal.items():
                slots = caps[key][mem]
                cost = 100.0 + dc * mem + pc * scfg["pim_channels"] * pm
                for rate in rates:
                    result = simulate_with_pos_slope(
                        trows, scfg, slots=slots, mem_gib=mem, bw_scale=bw, decode_batch=args.decode_batch,
                        dram_w_per_gib=dw, pim_w_per_ch=pw, pim_ch_mult=pm,
                        offered_rps=rate, ttft_slo_s=ttft_slo, tpot_slo_s=tpot_slo)
                    rows.append(dict(trace=tname, mem_gib=mem, dram=dram, system=key,
                                     label=scfg["label"], slots=slots, cost=cost,
                                     slice_k=scfg["slice_k"], **result))

    # Hash the deployed capacity/window functions, not unrelated CLI and
    # optimizer code that is under active development in the same modules.
    dependencies = (deployment.slot_capacity, deployment._reservation, deployment._layout,
                    deployment._fits, framework.prepare_batch, framework.memory_layout,
                    prefill.grid_layout, prefill.tensor_plan, dispatch.pool_windows,
                    dispatch.weight_mask, dispatch.has_pool_partner, plan_placement)
    obj = dict(
        schema=2, kind="analytical_projection",
        assumptions=dict(
            source_layers=2, projected_layers=LAYERS_7B, precision="BF16 / FP32 accumulation",
            decode_batch=args.decode_batch, prefill_padded_rows=[16, 32, 64],
            projection_bytes=plans["shared"]["projection_bytes"],
            capacity=dict(planner="prepare_batch", generation=p3.PLAN_GENERATE, max_seq=p3.KV_ROWS,
                          capture=False, fast_runtime=True, analytical_only_gib=[24]),
            trace_clipping=clipping, offered_load="absolute fixed across profiles",
            profiles=[dict(mem_gib=mem, dram=dram, bw_scale=bw, dram_w_per_gib=dw,
                           pim_w_per_ch=pw, pim_ch_mult=pm, dram_cost_per_gib=dc, pim_cost_per_ch=pc)
                      for mem, dram, bw, dw, pw, pm, dc, pc in PROFILES],
            limitations=[
                "Uniform layer costs. No calibration for embeddings, sampling or slice boundaries.",
                "M16 may use a matching active grid. Other gaps use weight streams and padded residual work.",
                "Missing context slopes use 1x4. Missing Decode B uses the nearest observed batch.",
                "Single-batch overlap coefficients apply only within legal windows. No 4P credit for 8P.",
                "Selective and G4 use G-half costs with plan-specific windows and capacity.",
                "LPDDR5X scales the estimated memory component only. Power and prices are assumptions.",
            ]),
        sources=dict(
            p3_sha256=digest(args.p3_json), base_sha256=digest(args.base_json),
            opt_sha256=digest(args.opt_json), config_sha256=digest(p3.QWEN7B_CFG_PATH),
            calibration_sha256=digest(args.calibration_json) if args.calibration_json else None,
            code_sha256={p.name: digest(p) for p in map(Path, (__file__, p3.__file__))},
            planning_sha256=hashlib.sha256("".join(map(inspect.getsource, dependencies)).encode()).hexdigest()),
        calibration=cal, capacities_4k_by_system=caps, runs=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {len(rows)} analytical projection rows to {args.out}")


if __name__ == "__main__":
    main()
