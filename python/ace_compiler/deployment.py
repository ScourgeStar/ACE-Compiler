"""Joint deployment search for cross-request ACE Prefill and DDR-PIM Decode.

Only memory feasibility is exact with respect to prepare_batch. Ranking estimates
are planning aids, never simulator measurements or a guarantee of SLO compliance.
"""

from collections import Counter
import hashlib
import json
import math
from statistics import median

from .framework import GUEST_GIB, prepare_batch, require
from .dispatch import pool_windows
from .placement import _integer, compile_adaptive_policy, plan_placement
from .prefill import apply_ffn_grid_layout, grid_layout, hybrid_tensor_plan


def _reservation(max_seq, generation):
    g = min(max_seq, _integer(generation, "generation", 1))
    return dict(prompt=range(max_seq - g + 1), max_new_tokens=g)


def _layout(cfg, placement, mem_gib, requests, slots, *, capture=False, **options):
    """24 GiB is a capacity-only point. Preserve the guest's power-of-two ABI."""
    require(type(mem_gib) is int and mem_gib in (*GUEST_GIB, 24), "unsupported memory size")
    probe = 32 if mem_gib == 24 else mem_gib
    layout = prepare_batch(cfg, requests, slots, capture, memory_gib=probe,
                           placement=placement, **options)
    if probe != mem_gib:
        total = mem_gib << 30
        base = (total if layout["window_base"] is None else
                total - layout["window_bytes"] if layout["memory_map"] == "shared_ddr"
                else total // 2 - layout.get("split_bytes", 0))
        require(layout["host_estimate_bytes"] <= base and
                (layout["window_base"] is None or base + layout["window_bytes"] <= total),
                "guest memory budget exceeded (24 GiB capacity analysis)")
        layout.update(memory_gib=mem_gib, host_budget_bytes=base, capacity_only=True)
        if layout["window_base"] is not None:
            layout["window_base"] = base
    return layout


def _fits(*args, **kwargs):
    try:
        return _layout(*args, **kwargs)
    except ValueError as exc:
        if not str(exc).startswith(("guest memory budget exceeded", "addressed PIM needs ")):
            raise
        return None


def slot_capacity(cfg, placement, mem_gib, max_seq, *, decode_batch=4, tensor_parallel=1,
                  prefill_threads=1, prefill_slice_layers=0, generation=128,
                  fast_runtime=True, capture=False):
    """Maximum concurrent slots for an explicit prompt/generation reservation."""
    require(type(max_seq) is int and 1 <= max_seq <= cfg["max_position_embeddings"],
            "invalid maximum sequence length")
    r = _reservation(max_seq, generation)
    def fits(n):
        return _fits(cfg, placement, mem_gib, [r]*n, n, capture=capture,
                     decode_batch=decode_batch, tensor_parallel=tensor_parallel,
                     prefill_threads=prefill_threads, prefill_slice_layers=prefill_slice_layers,
                     fast_runtime=fast_runtime) is not None
    # Exponential search also bounds work for tiny models with a high slot limit.
    lo, hi = 0, 1
    while hi <= 65536 and fits(hi):
        lo, hi = hi, hi * 2
    hi = min(65537, hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo

def _grid_fits(cfg, placement, mem_gib, requests, slots, *, ffn_tensor_parallel=None,
               pim_lm_head=False, **options):
    """Charge FFN scratch after the historical unified-grid layout, including 24 GiB."""
    tp = options.get("tensor_parallel", 1)
    layout = _fits(cfg, placement, mem_gib, requests, slots, **options)
    if layout is None:
        return None
    try:
        apply_ffn_grid_layout(layout, cfg, tp, options.get("prefill_threads", 1), ffn_tensor_parallel)
        if pim_lm_head:
            from .framework import apply_head_layout
            apply_head_layout(layout, cfg, {"pim_lm_head": True}, mem_gib)
        return layout
    except ValueError as exc:
        if str(exc).startswith("guest memory budget exceeded"):
            return None
        raise


def grid_slot_capacity(cfg, placement, mem_gib, max_seq, *, ffn_tensor_parallel=None,
                       generation=128, pim_lm_head=False, **options):
    """Maximum slots with independent attention/FFN grids. Keep P4/P5 calibration intact."""
    options.setdefault("fast_runtime", True)
    options.setdefault("decode_batch", 4)
    require(type(pim_lm_head) is bool and (not pim_lm_head or
            (options["fast_runtime"] and placement["policy"] == "shared" and not cfg["vocab_size"] % 32)),
            "invalid PIM lm_head layout")
    tp = options.get("tensor_parallel", 1)
    if ffn_tensor_parallel is not None and ffn_tensor_parallel != tp:
        apply_ffn_grid_layout({}, cfg, tp, options.get("prefill_threads", 1), ffn_tensor_parallel)
    upper = slot_capacity(cfg, placement, mem_gib, max_seq, generation=generation, **options)
    if not upper or (not pim_lm_head and ffn_tensor_parallel in (None, tp)):
        return upper
    # More partials can only decrease the unified-grid upper bound.
    r = _reservation(max_seq, generation)
    def fits(n):
        return _grid_fits(cfg, placement, mem_gib, [r]*n, n,
                          ffn_tensor_parallel=ffn_tensor_parallel, pim_lm_head=pim_lm_head,
                          **options) is not None
    if fits(upper):
        return upper
    lo = 0
    while upper - lo > 1:
        mid = (lo + upper) // 2
        if fits(mid):
            lo = mid
        else:
            upper = mid
    return lo


# Milliseconds per two Qwen2.5-7B layers, M64. Reference points come from
# p4_7b_tp_opt.json (P3 for 1x1 and 2x1). Unobserved grids use interpolation.
_GRID_MS = {"1x1": 174.096, "2x1": 118.530, "4x1": 105.069, "2x2": 68.134,
            "1x4": 53.330, "2x4": 44.943}
_REF_BYTES = 932184064

# Paired standalone 8P Prefill points from p6_7b_p0_8p_reuse.json. Both
# grids were measured on the same simulator, at pos=0 without a Decode.
_GRID_8P_MS = {16: (26.4158, 19.3516), 32: (36.4576, 24.2363), 64: (44.8086, 34.1260)}

_DDR = dict(pim_quantum_divisor=8, pim_host_turn_ns=0.0, pim_rank_stagger=False,
            pim_dual_row_buffer=False)
_DYNAMIC = dict(tpot_slo_ns=0, ttft_slo_ns=0, slice_coarse=0)


def _launch_options(launch, depth):
    """Reject unrecognized, inactive or unrepresentable deployment settings."""
    require(isinstance(launch, dict) and launch.keys() <= (_DDR.keys() | _DYNAMIC.keys()),
            "unknown deployment launch option")
    opts = {**_DDR, **_DYNAMIC, **launch}
    for name in _DYNAMIC:
        require(_integer(opts[name], name) <= (depth if name == "slice_coarse" else (2**64-1)//10),
                f"invalid {name}")
    require(opts["tpot_slo_ns"] or not (opts["ttft_slo_ns"] or opts["slice_coarse"]),
            "dynamic cadence requires --tpot-slo-ns")
    require(_integer(opts["pim_quantum_divisor"], "pim_quantum_divisor", 2) <= 2**32-1,
            "invalid PIM quantum divisor")
    turn = opts["pim_host_turn_ns"]
    require(type(turn) in (int, float) and math.isfinite(turn) and turn >= 0, "invalid PIM host turn")
    require(all(type(opts[name]) is bool for name in ("pim_rank_stagger", "pim_dual_row_buffer")),
            "invalid PIM mode")
    require(not (opts["pim_dual_row_buffer"] and (turn or opts["pim_rank_stagger"])),
            "dual row buffer bypasses host turns and rank staggering")
    return opts


def _key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _positive(x, name):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, f"invalid {name}")
    return x


def _rows(m):
    return 16 if m <= 16 else 32 if m <= 32 else 64


_CONTEXTS = (128, 512, 1024, 2048, 4096)
_PAIR_BATCHES = {"1x4": (1, 3), "2x4": (1, 3, 4)}


def _pair_costs(rows, standalone):
    """Keep two-layer pairs separate from full-model service observations."""
    require(len(rows) == 11, "expected a complete TP4 pair sweep and one 8P tail")
    indexed = {r.get("tag"): r for r in rows}
    ref = next(r for r in standalone if r["tag"] == "cal_dec_shared_t4_b1_s128")
    source = ref["source"]
    provenance = rows[0]["source"]
    require(provenance["ddr"] == dict(ranks_per_channel=2, banks_per_rank=32,
            bank_groups_per_rank=8, tREFI=3900000, tRFC=295000, pim_quantum_divisor=8),
            "unexpected DDR geometry")
    binary = {}
    for r in standalone:
        src = r["source"]
        require(r["roi_2l_us"] == (r["roi_end_tick"]-r["roi_begin_tick"])/1e6
                and binary.setdefault(r["placement"], r["elf_sha256"]) == r["elf_sha256"],
                "inconsistent standalone ROI or executable")
        if r["mode"] == "decode":
            require(src["tools"] == source["tools"] and src["driver_sha256"] == source["driver_sha256"]
                    and r["commands"] == 14+16*r["b"] and r["kv_publications"] == 2*r["b"]
                    and r["max_quantum_ns"] > 0, "incompatible Decode calibration")
        elif "sha256" in src:
            require(src["sha256"]["gem5.fast"] == source["tools"]["gem5.fast"]
                    and src["sha256"]["se_ace_pim.py"] == source["tools"]["se"]
                    and src["sha256"]["qwen7b_tp_driver.c"] == source["driver_sha256"],
                    "incompatible Prefill calibration")
        else:
            require(src["tools"] == source["tools"] and src["driver_sha256"] == source["driver_sha256"],
                    "incompatible Prefill calibration")

    def timing(grid, batch, mode):
        paired = mode != "prefill"
        tag = f"cal_pair_{grid}_b{batch}_s128_{mode}" if paired else "cal_pre_2x4_m16_pos0"
        r = indexed.get(tag)
        pt = int(grid[0])*4
        m = 64 if paired else 16
        active = pt if paired else 4
        nc = pt+int(paired)
        args = [mode, str(m), str(batch), "128", "0", str(pt), str(int(paired)), "fused", "1", "1342177280"]
        expected = dict(grid=grid, bundle="shared_t4", placement="shared", tp=4, b=batch, m=m,
                        mode=mode, pos_offset=0, s_kv=128, prefill_threads=pt, num_cores=nc,
                        decode_thread=int(paired), guest_path_bytes=46, guest_args=args,
                        active_grid=grid if paired else "1x4", dec_batches=1, attn_order="fused",
                        refresh_deadline_misses=0, commands=14+16*batch if paired else 0,
                        rank_jobs=108+72*batch if paired else 0,
                        kv_publications=2*batch if paired else 0, elf_sha256=ref["elf_sha256"],
                        matrix_ops=[910336*m//active]*active + [0]*(nc-active))
        require(r and all(r.get(k) == v for k, v in expected.items()) and r["source"] == provenance
                and provenance["tools"] == source["tools"] and provenance["driver_sha256"] == source["driver_sha256"]
                and r["roi_2l_us"] == (r["roi_end_tick"]-r["roi_begin_tick"])/1e6
                and (r["max_quantum_ns"] > 0 if paired else r["max_quantum_ns"] == 0)
                and 0 <= r["pre_ovlp_2l_us"] <= r["active_2l_us"]
                and (r["pre_ovlp_2l_us"] > 0) == (mode == "cross"), f"incompatible 2L observation {tag}")
        return _positive(r["roi_2l_us"], "2L pair ROI")/1000

    pairs = {g: {str(b): [timing(g, b, p) for p in ("serial", "cross")] for b in batches}
             for g, batches in _PAIR_BATCHES.items()}
    return dict(tail_8p=timing("2x4", 4, "prefill"), pairs=pairs)


def shape_costs(rows):
    """Compact P4 standalone timings, optionally combined with the P5 pair sweep."""
    require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), "expected 2L shape rows")
    if len(rows) == 53:
        base = [r for r in rows if r.get("grid") == "1x4" and r.get("mode") in ("decode", "prefill")]
        extra = [r for r in rows if r.get("grid") != "1x4" or r.get("mode") not in ("decode", "prefill")]
        require(len(base) == 42, "need the full standalone sweep")
        costs = shape_costs(base)
        try:
            costs.update(_pair_costs(extra, base), rows_sha256=_key(rows), kind="qwen7b_2l_paired")
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed pair sweep") from exc
        return costs
    timings = {}
    for r in rows:
        require(isinstance(r, dict) and r.get("grid") == "1x4" and r.get("pos_offset") == 0
                and r.get("attn_order") == "fused" and r.get("dec_batches") == 1
                and r.get("refresh_deadline_misses") == 0 and r.get("mode") in ("decode", "prefill")
                and r.get("placement") in ("shared", "full"), "invalid standalone P4 measurement")
        if r["mode"] == "prefill":
            require(r["placement"] == "shared", "expected shared Prefill timing")
            tag = f"cal_pre_1x4_m{r['m']}_pos0"
        else:
            tag = f"cal_dec_{r['placement']}_t4_b{r['b']}_s{r['s_kv']}"
        require(tag == r.get("tag") and tag not in timings, "duplicate or mislabeled P4 timing")
        timings[tag] = _positive(r.get("roi_2l_us"), "2L ROI") / 1000
    require(len(timings) == 42, "need 42 standalone measurements")
    try:
        return dict(kind="qwen7b_2l_standalone", rows_sha256=_key(rows),
                    pre=[timings[f"cal_pre_1x4_m{m}_pos0"] for m in (16, 32)],
                    dec={p: [[timings[f"cal_dec_{p}_t4_b{b}_s{s}"] for s in _CONTEXTS]
                             for b in range(1, 5)] for p in ("shared", "full")})
    except KeyError as exc:
        raise ValueError(f"missing shape measurement {exc}") from exc


def _validate_costs(cfg, costs):
    require((cfg["model_type"], cfg["num_hidden_layers"], cfg["hidden_size"],
             cfg["intermediate_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
             cfg["head_dim"]) == ("qwen2", 28, 3584, 18944, 28, 4, 128),
            "standalone shape costs require Qwen2.5-7B dimensions")
    require(isinstance(costs, dict) and costs.get("kind") in ("qwen7b_2l_standalone", "qwen7b_2l_paired")
            and isinstance(costs.get("rows_sha256"), str) and len(costs["rows_sha256"]) == 64
            and isinstance(costs.get("pre"), list) and len(costs["pre"]) == 2
            and isinstance(costs.get("dec"), dict) and set(costs["dec"]) == {"shared", "full"},
            "invalid standalone timing table")
    if costs["kind"] == "qwen7b_2l_paired":
        _positive(costs.get("tail_8p"), "8P tail")
        pairs = costs.get("pairs")
        require(isinstance(pairs, dict) and pairs.keys() == _PAIR_BATCHES.keys(), "invalid pair grids")
        for g, batches in _PAIR_BATCHES.items():
            require(isinstance(pairs[g], dict) and set(pairs[g]) == set(map(str, batches)), "invalid pair batches")
            for obs in pairs[g].values():
                require(isinstance(obs, list) and len(obs) == 2, "missing serial/cross control")
                for value in obs:
                    _positive(value, "paired ROI")
    else:
        require("pairs" not in costs and "tail_8p" not in costs, "pairs in a standalone table")
    for p in costs["pre"]:
        _positive(p, "Prefill timing")
    for curves in costs["dec"].values():
        require(isinstance(curves, list) and len(curves) == 4, "expected B=1..4 timings")
        for curve in curves:
            require(isinstance(curve, list) and len(curve) == len(_CONTEXTS), "incomplete context curve")
            for v in curve:
                _positive(v, "Decode timing")


def _context_cost(curve, kv):
    # The runtime counts the current token. The benchmark times its append.
    x = max(kv-1, _CONTEXTS[0])
    for i in range(1, len(_CONTEXTS)):
        lo, hi = _CONTEXTS[i-1:i+1]
        if x <= hi:
            return curve[i-1] + (curve[i]-curve[i-1]) * (x-lo)/(hi-lo)
    return curve[-1] + max(0, curve[-1]-curve[-2]) * (x-hi)/(hi-lo)


def _validated_profile(cfg, profile):
    """Each point is a full Prefill chunk and its paired Decode opportunities."""
    if profile is None:
        return []
    require(isinstance(profile, dict) and profile.get("model_sha256") == _key(cfg)
            and profile.get("version") == 1 and isinstance(profile.get("points"), list),
            "expected version 1 performance profile for this normalized model")
    for p in profile["points"]:
        require(isinstance(p, dict) and isinstance(p.get("grid"), str)
                and p.get("placement") in ("shared", "staggered", "selective", "full")
                and type(p.get("private_l2")) is bool and type(p.get("decode_thread")) is bool,
                "invalid deployment profile point")
        if "ffn_tensor_parallel" in p:
            require(p["grid"] == "2x4" and type(p["ffn_tensor_parallel"]) is int
                    and p["ffn_tensor_parallel"] in (4, 8), "invalid FFN grid in profile")
            hybrid_tensor_plan(cfg, 4, p["ffn_tensor_parallel"])
        for f in ("batch", "rows", "group_size", "kv", "k", "replica_bytes"):
            _integer(p.get(f), f, 1 if f in ("batch", "rows", "group_size") else 0)
        require(p["k"] <= cfg["num_hidden_layers"] and p["rows"] <= 64 and p["batch"] <= 64
                and p["kv"] <= cfg["max_position_embeddings"], "invalid profile extent")
        if p["placement"] == "selective":
            require(isinstance(p.get("masks"), list) and len(p["masks"]) == cfg["num_hidden_layers"]
                    and all(type(m) is int and 0 <= m <= 127 for m in p["masks"]),
                    "selective profile requires layer masks")
        for f in ("serial_ms", "cross_ms"):
            _positive(p.get(f), f)
    return profile["points"]


def _grid_training(profile, inputs):
    """Check P6 epoch receipts before using a paired timing as a grid score."""
    source = (profile or {}).get("source", {})
    if not isinstance(source, dict) or source.get("kind") != "gem5_grid_epoch":
        return
    try:
        hw = source["hardware"]
        require((inputs["cores"], inputs["mem_gib"], inputs["private_l2"], inputs["slots_required"],
                 inputs["l2_bytes"]) == (hw["num_cores"], hw["memory_gib"], hw["private_l2"],
                 hw["slots"], 512*1024) and hw["dram"] == "ddr5_4ch"
                and hw["pim_detail"] and hw["pim_cacheable_io"] and hw["stable_argv"]
                and hw["pim_quantum_divisor"] == 8 and not inputs.get("pim_lm_head")
                and inputs.get("launch", {**_DDR, **_DYNAMIC}) == {**_DDR, **_DYNAMIC},
                "grid profile and deployment platform differ")
        grids = {row["ffn_tensor_parallel"]: row for row in source["grids"]}
        require(len(profile["points"]) == len(source["grids"]) == 2
                and set(grids) == {p["ffn_tensor_parallel"] for p in profile["points"]} == {4, 8},
                "missing paired grid")
        receipts = set()
        for p in profile["points"]:
            row = grids[p["ffn_tensor_parallel"]]
            require(row["weights_sha256"] == source["work"]["weights_sha256"]
                    and row["reference"]["greedy_match"] is True
                    and all(0 <= row["reference"][k] < 1e-2 for k in ("max_abs_logits", "max_abs_kv"))
                    and p["placement"] == "shared" and p["decode_thread"] and p["private_l2"]
                    and (p["grid"], p["k"], p["kv"], p["batch"], p["rows"]) == ("2x4", 0, 17, 1, 64),
                    "invalid grid control")
            for mode in ("serial", "cross"):
                obs = row[mode]
                e = obs["epoch"]
                receipts.add(obs["receipt_sha256"])
                require(e["chunk"] == p["rows"] and e["prefill"] == 2 and e["decodes"] == [1]
                        and sum(obs["matrix_ops_per_core"]) == source["work"]["matrix_ops"]
                        and obs["refresh_misses"] == 0 and 0 < obs["max_quantum_ns"] < 3900
                        and 0 <= e["start_ns"] < e["end_ns"]
                        and e["end_ns"]*1000 <= obs["roi_end_tick"]-obs["roi_begin_tick"]
                        and p[mode+"_ms"] == (e["end_ns"]-e["start_ns"])/1e6,
                        "invalid paired epoch timing")
        require(len(receipts) == 4 and all(len(d) == 64 for d in receipts),
                "missing or duplicate grid receipt")
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("malformed grid profile") from exc


def _matching(points, grid, pl, k, dedicated, private_l2, ffn_tp):
    tp = int(grid.split("x")[1])
    return [p for p in points if p["grid"] == grid and p["placement"] == pl["policy"]
            and p.get("ffn_tensor_parallel", tp) == ffn_tp
            and p["group_size"] == pl.get("group_size", 1) and p["k"] == k
            and p["replica_bytes"] == pl["replica_bytes"]
            and (pl["policy"] != "selective" or p["masks"] == pl["masks"])
            and p["decode_thread"] == dedicated and p["private_l2"] == private_l2]


def _trained_policy(cfg, pl, points, dedicated, private_l2, goal, l2):
    """Fit one monotone KV boundary per M/B bin by minimizing measured regret."""
    table = compile_adaptive_policy(cfg, pl, l2_bytes=l2, latency_goal=goal)
    base = "min_kv_for_cross"
    target = base + "_dedicated" if dedicated else base
    if dedicated and not private_l2:
        table[target] = [row[:] for row in table[base]]
    fitted = []
    for i, m in enumerate((16, 32, 64)):
        for j in range(3):
            cases = [p for p in points if _rows(p["rows"]) == m and min(3, p["batch"]) == j+1]
            if not cases:
                continue
            def cost(boundary):
                return sum(p["serial_ms"] if p["kv"] < boundary else p["cross_ms"] for p in cases)
            # Boundaries are uint32_t and KV extents fit the guest int32_t ABI.
            best = min({0, *(p["kv"]+1 for p in cases)}, key=lambda t: (cost(t), t))
            table[target][i][j] = best
            fitted.append(dict(row_bucket=m, batch_bucket=j+1, samples=len(cases),
                               min_kv=best, train_cost_ms=cost(best)))
    table.update(fit=fitted, private_l2=private_l2, decode_thread=dedicated)
    return table


def _placements(cfg, strict, budgets, benefits):
    shared = plan_placement(cfg, "shared")
    if not strict:
        yield shared
    depth = cfg["num_hidden_layers"]
    # No mixed replica/channel masks under strict isolation.
    if depth > 1:
        for g in dict.fromkeys((depth//2, min(4, depth-1))):
            group = dict(group_size=g, layer_skew=g)
            yield plan_placement(cfg, "staggered", **group)
            if not strict:
                seen = set()
                for b in budgets:
                    p = plan_placement(cfg, "selective", b, benefits, **group)
                    if p["replica_bytes"] and tuple(p["masks"]) not in seen:
                        seen.add(tuple(p["masks"]))
                        yield p
    yield plan_placement(cfg, "full")


def _grids(cfg, cores, max_seq, hybrid):
    for pt in (1, 2, 4, 8):
        if pt > cores:
            continue
        for tp in (1, 2, 4):
            try:
                grid_layout(cfg, max_seq, tp, pt)
            except ValueError:
                continue
            grid = f"{pt//tp}x{tp}"
            yield pt, tp, grid, tp
            if hybrid and (pt, tp) == (8, 4):
                try:
                    hybrid_tensor_plan(cfg, tp, 8)
                except ValueError:
                    continue
                yield pt, tp, grid, 8


def _base_latency(cfg, pl, grid, rows, kv, batch, benefits, costs=None, *, dedicated=False):
    # A weight pass is a lower bound even for one valid row. The ranking
    # proxy uses the same DDR5-4400 transfer floor as the service model.
    m = _rows(rows)
    groups, tp = map(int, grid.split("x"))
    active = min(groups, m // 16)
    p = _GRID_MS.get(grid, math.sqrt(_GRID_MS["1x1"]*_GRID_MS["2x2"])
                     if grid == "1x2" else _GRID_MS["2x2"])
    scale = pl["projection_bytes"] / _REF_BYTES
    stream_ms = _REF_BYTES / (4 * 17.6e6)
    pre = (active*stream_ms + max(0, p - groups*stream_ms)*m/64) * scale
    # P3 standalone B4 DDR5-PIM S=128/512. Smaller batches retain one weight pass.
    if pl["policy"] == "shared":
        d128, d512, factor, efficiency = 6.46862, 7.77750, 1, 0.41
    elif pl["policy"] == "full":
        d128, d512, factor, efficiency = 11.02742, 12.39343, 68.657/53.144, 0.98
    else:
        d128, d512, factor, efficiency = 11.02742, 12.39343, 59.703/53.144, 0.99
    slope = (d512-d128) / (384*4)
    dec = ((d128-512*slope)*scale + batch*max(0, kv-1)*slope *
           (cfg["num_hidden_layers"] * cfg["hidden_size"] / (2*3584)))
    if costs is not None:
        if tp == 4 and active == 1 and m in (16, 32):
            pre = costs["pre"][m//16-1] * scale
        curve = costs["dec"]["shared" if pl["policy"] == "shared" else "full"][batch-1]
        dec = _context_cost(curve, kv) * scale
        if grid != "1x4":
            efficiency = 0.0
        if costs.get("pairs") and pl["policy"] == "shared":
            if grid == "2x4" and m == 16:
                pre = costs["tail_8p"] * scale
            # Match the actual grid and launch mode. Never borrow the 8P
            # overlap coefficient for cooperative dispatch or a tail kernel.
            # B2 is equidistant between B1 and B3. Use B3, as in trace replay.
            anchor = 3 if batch == 2 else batch
            pair = costs["pairs"].get(grid, {}).get(str(anchor))
            if pair and rows == 64 and dedicated:
                serial, cross = pair
                standalone = costs["dec"]["shared"][anchor-1][0]
                possible = min(serial-standalone, standalone)
                require(possible > 0, "paired ROI must include Prefill")
                efficiency = min(1.0, (serial-cross)/possible)
    pre *= factor
    if pl["policy"] == "selective" and benefits is not None:
        # Measured net avoided nanoseconds, not a read-byte proxy.
        pre = max(pre / factor, pre - pl["score"]/1e6)
    return pre, dec, efficiency


def _overlap_shape(depth, pl, k, dedicated):
    """Represent durations as fractions of a full Prefill and one Decode."""
    width = k or depth
    group = pl.get("group_size", 1)
    skew = pl.get("layer_skew", 0)
    channels = [12 if (i//group) % 2 else 3 for i in range(depth)]
    plan = dict(layers=depth, placement=pl, layer_channels=channels, layer_skew=skew)
    slices = []
    for start in range(0, depth, width):
        end = min(depth, start+width)
        if skew and dedicated:
            spans = [(pe-p, de-d) for p, pe, d, de in pool_windows(plan, start, end)
                     if pe > p and de > d]
        else:
            paired = max(0, min(end, depth-skew)-start)
            spans = [(paired, depth if dedicated and not skew else paired)]
        slices.append((end-start, spans))
    return slices

def _estimate(cfg, pl, grid, batch, shape, rows, kv, policy, points, slots, benefits, goal, costs,
              *, hybrid=False, ffn_tp=None):
    """Saturated service proxy. Each eligible slice admits at most one batch."""
    layers = cfg["num_hidden_layers"]
    dedicated = policy["decode_thread"]
    pre, dec, eff = _base_latency(cfg, pl, grid, rows, kv, batch, benefits, costs, dedicated=dedicated)
    if hybrid and grid == "2x4":
        # Use the 8P sweep only as a Prefill ranking proxy. An unpaired
        # Hybrid grid gets no overlap credit from another layout or release.
        factor = {"shared": 1.0, "full": 68.657/53.144}.get(pl["policy"], 59.703/53.144)
        pre = _GRID_8P_MS[_rows(rows)][int(ffn_tp == 8)] * pl["projection_bytes"] / _REF_BYTES * factor
        if pl["policy"] == "selective" and benefits is not None:
            pre = max(pre / factor, pre - pl["score"]/1e6)
        eff = 0.0
    if not dedicated:
        eff *= 0.5
    table = policy["min_kv_for_cross_dedicated" if dedicated else "min_kv_for_cross"]
    serial = kv < table[(16, 32, 64).index(_rows(rows))][min(batch, 3)-1]
    durations = []
    for span, windows in shape:
        elapsed = pre * span / layers
        if slots > 1:
            elapsed += dec
            if not serial:
                elapsed -= eff * sum(min(pre*p/layers, dec*d/layers) for p, d in windows)
        durations.append(elapsed)
    hits = [p for p in points if p["batch"] == batch and p["kv"] == kv and p["rows"] == rows]
    if hits and slots > 1:
        key = "serial_ms" if serial else "cross_ms"
        ratio = median(p[key] for p in hits) / sum(durations)
        durations = [t*ratio for t in durations]
    chunk = sum(durations)
    # At a steady ready queue, a slot can wait ceil(ready/B) opportunities.
    interval = max(durations) * math.ceil((slots-1)/batch) if slots > 1 else dec
    w = {"balanced": 0.5, "ttft": 0.8, "tpot": 0.2}[goal]
    footprint = 1 + pl["replica_bytes"]/pl["projection_bytes"]
    score = (chunk**w * interval**(1-w) if slots > 1 else chunk) * footprint
    return dict(score=score, chunk_ms=chunk, token_interval_ms=interval,
                source=("matched-profile" if hits and slots > 1 else
                        "analytical-8p-prefill" if hybrid and grid == "2x4" else
                        "analytical-with-2l-calibration" if costs and costs.get("pairs") else
                        "analytical-with-standalone-costs" if costs else "analytical"),
                sample_count=len(hits) if slots > 1 else 0,
                modeled_policy="serial" if serial or slots == 1 else "cross")


def recommend(cfg, *, mem_gib=32, cores=5, max_seq=None, slots_required=1,
              decode_batch=4, tpot_slo_ms=None, ttft_slo_ms=None, l2_bytes=512*1024,
              strict_channel_isolation=False, latency_goal="balanced", generation=128,
              rows=64, kv=None, private_l2=True, replica_budgets=None, benefits=None,
              profile=None, capture=False, measured_only=False, costs=None, preserve_pairing=False,
              hybrid=False, launch=None, pim_lm_head=False):
    """Enumerate executable, memory-legal grid/placement/cadence/batch candidates.

    An unsatisfied hard memory constraint raises. SLOs are soft surrogate
    constraints; report the least violation if none of the candidates meets them.
    """
    for value, name in ((cores, "cores"), (slots_required, "slots_required"),
                        (decode_batch, "decode_batch"), (l2_bytes, "l2_bytes")):
        _integer(value, name, 1)
    require(slots_required <= 65536, "too many slots")
    require(type(hybrid) is bool, "invalid hybrid flag")
    require(type(pim_lm_head) is bool and (not pim_lm_head or
            (not strict_channel_isolation and not cfg["vocab_size"] % 32 and costs is None)),
            "PIM lm_head requires shared placement, a vocabulary divisible by 32 and no CPU calibration")
    depth = cfg["num_hidden_layers"]
    controls = _launch_options({} if launch is None else launch, depth)
    dynamic = controls["tpot_slo_ns"] > 0
    require(not dynamic or (slots_required > 1 and depth > 1),
            "dynamic cadence requires multiple slots and multiple layers")
    if costs is not None:
        require(not hybrid and launch is None, "P4/P5 shape calibration excludes P6 grid and launch options")
        _validate_costs(cfg, costs)
        require(decode_batch <= 4 and private_l2 and l2_bytes == 512*1024,
                "P4 shape calibration requires B<=4 and private 512 KiB L2")
    require(all(type(v) is bool for v in (strict_channel_isolation, private_l2, capture, measured_only,
                                         preserve_pairing)),
            "invalid boolean deployment constraint")
    require(latency_goal in ("balanced", "ttft", "tpot"), "invalid latency_goal")
    max_seq = min(4096, cfg["max_position_embeddings"]) if max_seq is None else max_seq
    require(type(max_seq) is int and 1 <= max_seq <= cfg["max_position_embeddings"],
            "invalid maximum sequence length")
    kv = min(128, max_seq) if kv is None else kv
    require(type(kv) is int and 0 <= kv <= max_seq and type(rows) is int and 1 <= rows <= 64,
            "invalid profiling shape")
    rows = min(max_seq, rows)
    if tpot_slo_ms is not None:
        _positive(tpot_slo_ms, "TPOT target")
    if ttft_slo_ms is not None:
        _positive(ttft_slo_ms, "TTFT target")
    inputs = dict(mem_gib=mem_gib, cores=cores, max_seq=max_seq, slots_required=slots_required,
                  decode_batch=decode_batch, tpot_slo_ms=tpot_slo_ms, ttft_slo_ms=ttft_slo_ms,
                  l2_bytes=l2_bytes, strict_channel_isolation=strict_channel_isolation,
                  latency_goal=latency_goal, generation=generation, rows=rows, kv=kv,
                  private_l2=private_l2, replica_budgets=replica_budgets, benefits=benefits,
                  profile=profile, capture=capture, measured_only=measured_only, costs=costs)
    if preserve_pairing:
        inputs["preserve_pairing"] = True
    if hybrid:
        inputs["hybrid"] = True
    if pim_lm_head:
        inputs["pim_lm_head"] = True
    if launch is not None:
        inputs["launch"] = controls
    total = plan_placement(cfg, "shared")["projection_bytes"]
    if replica_budgets is None:
        replica_budgets = [total//n for n in (16, 8, 4)]
    require(isinstance(replica_budgets, list) and len(replica_budgets) <= 16,
            "expected up to 16 replica budgets")
    budgets = sorted(set(_integer(v, "replica_budget") for v in replica_budgets))
    if benefits is not None:
        plan_placement(cfg, "selective", 0, benefits)
    records = _validated_profile(cfg, profile)
    _grid_training(profile, inputs)
    if records:
        require(profile.get("pim_lm_head", False) is pim_lm_head,
                "profile and deployment lm_head backends differ")
        require(_launch_options(profile.get("launch", {}), depth) == controls,
                "profile and deployment launch options differ")
    require(not measured_only or records, "measured-only search needs a paired profile")
    workers = (False, True) if cores > 1 and slots_required > 1 else (False,)
    grids = [(worker, pt, tp, grid, ftp) for worker in workers
             for pt, tp, grid, ftp in _grids(cfg, cores-int(worker), max_seq, hybrid)]
    requests = [_reservation(max_seq, generation)] * slots_required
    upper = min(decode_batch, max(1, slots_required-1), 64)
    batches = sorted({1, upper, *(b for b in (2, 3, 4, 8, 16, 32) if b < upper),
                      *(p["batch"] for p in records if p["batch"] <= upper)})
    steps = [0] if slots_required == 1 else sorted(
        {0, *(v for v in (1, 2, 4, depth//4, depth//2) if 0 < v < depth),
         *(p["k"] for p in records)})
    if dynamic:
        steps = [k for k in steps if 0 < k < depth and k <= (controls["slice_coarse"] or depth)]
    options, rejected = [], Counter()
    best = best_key = None
    seen = set()
    for original in _placements(cfg, strict_channel_isolation, budgets, benefits):
        if pim_lm_head and original["policy"] != "shared":
            continue
        for k in steps:
            variants = {w: original for w in workers}
            if preserve_pairing and True in workers and original["policy"] == "selective":
                from .replica_windows import conservative_plan
                variants[True] = conservative_plan(cfg, original, k)
            shapes = {w: _overlap_shape(depth, candidate, k, w) for w, candidate in variants.items()}
            for worker, pt, tp, grid, ftp in grids:
                pl = variants[worker]
                if preserve_pairing and worker and pl["policy"] == "selective":
                    identity = (k, grid, ftp, pl.get("group_size", 1), tuple(pl["masks"]))
                    if not pl["replica_bytes"] or identity in seen:
                        continue
                    seen.add(identity)
                points = _matching(records, grid, pl, k, worker, private_l2, ftp)
                policy = _trained_policy(cfg, pl, points, worker, private_l2, latency_goal, l2_bytes)
                for b in batches:
                    args = dict(decode_batch=b, prefill_slice_layers=k, tensor_parallel=tp,
                                prefill_threads=pt, fast_runtime=True, capture=capture)
                    if ftp != tp:
                        args["ffn_tensor_parallel"] = ftp
                    if pim_lm_head:
                        args["pim_lm_head"] = True
                    layout = _grid_fits(cfg, pl, mem_gib, requests, slots_required, **args)
                    if layout is None:
                        rejected[pl["policy"]] += 1
                        continue
                    est = _estimate(cfg, pl, grid, b, shapes[worker], rows, kv, policy, points,
                                    slots_required, benefits, latency_goal, costs, hybrid=hybrid, ffn_tp=ftp)
                    if measured_only and not est["sample_count"]:
                        continue
                    violation = sum(max(0, metric/target - 1) for metric, target in (
                        (est["chunk_ms"], ttft_slo_ms),
                        (est["token_interval_ms"], tpot_slo_ms)) if target is not None)
                    item = dict(grid=grid, placement=pl["policy"], group_size=pl.get("group_size", 1),
                                replica_bytes=pl["replica_bytes"], k=k, batch=b, decode_thread=worker,
                                replica_budget_bytes=pl["replica_budget_bytes"],
                                violation=violation, **est)
                    if ftp != tp:
                        item.update(ffn_tensor_parallel=ftp, ffn_grid=layout["ffn_grid"])
                    if pim_lm_head:
                        item["pim_lm_head"] = True
                        if not est["sample_count"]:
                            item["lm_head_cost"] = "capacity-only, no latency calibration"
                    if costs and costs.get("pairs") and not est["sample_count"]:
                        anchor = 3 if b == 2 else b
                        if (worker and pl["policy"] == "shared" and rows == 64
                                and str(anchor) in costs["pairs"].get(grid, {})):
                            item["pair_anchor"] = dict(grid=grid, layers=2, k=0, rows=64, batch=anchor,
                                                       kv=129, borrowed_batch=anchor != b)
                    options.append(item)
                    # Deterministic tie break. A tie favors the lower memory/core demand.
                    rank = (violation, est["score"], pl["replica_bytes"], pt+int(worker), k)
                    if best_key is None or rank < best_key:
                        best_key = rank
                        best = (pl, args, layout, policy, item)
    if best is None:
        strict = " with strict channel isolation" if strict_channel_isolation else ""
        mode = " with matching paired observations" if measured_only else ""
        raise ValueError(f"no feasible deployment{strict}{mode} for {slots_required} slots at {mem_gib} GiB")
    pl, args, layout, policy, selected = best
    capacity = grid_slot_capacity(cfg, pl, mem_gib, max_seq, generation=generation, **args)
    extra = {name: selected[name] for name in ("ffn_tensor_parallel", "ffn_grid", "pim_lm_head")
             if name in selected}
    return dict(version=1, model_sha256=_key(cfg), inputs=inputs, cores=cores,
                prefill_threads=args["prefill_threads"], tensor_parallel=args["tensor_parallel"],
                prefill_grid=selected["grid"], attention_order="fused", decode_thread=selected["decode_thread"],
                prefill_slice_layers=selected["k"], decode_batch=selected["batch"],
                placement=pl, replica_bytes=pl["replica_bytes"], adaptive_policy=policy,
                estimated_max_slots=capacity, slots_sufficient=capacity >= slots_required,
                capacity_only=mem_gib not in GUEST_GIB, host_bytes=layout["host_estimate_bytes"],
                window_bytes=layout["window_bytes"], decision_reason="min_slo_violation_then_weighted_latency",
                selected=selected, candidates=options, rejected_capacity=dict(rejected), **extra)


def validate_deployment(cfg, plan):
    require(isinstance(plan, dict) and plan.get("version") == 1 and plan.get("model_sha256") == _key(cfg),
            "deployment model or version mismatch")
    args = plan.get("inputs")
    require(isinstance(args, dict), "deployment has no inputs")
    try:
        if "training" in args:
            from .cadence import fit_cadence
            rebuilt = fit_cadence(cfg, args["training"], args["design"])
        else:
            rebuilt = recommend(cfg, **args)
    except (KeyError, TypeError) as e:
        raise ValueError("invalid deployment inputs") from e
    require(_key(plan) == _key(rebuilt), "cannot reproduce deployment decision")
    require(not rebuilt["capacity_only"], "24 GiB is for capacity analysis only")
    return rebuilt

def runtime_options(deployment, engine, *, live=False, timed=False):
    """Resolve exactly the launch options owned by a compiled deployment."""
    c = deployment["inputs"]
    controls = {**_DDR, **_DYNAMIC, **c.get("launch", {})}
    require(not controls["tpot_slo_ns"] or (timed and not live),
            "dynamic cadence deployment requires replay")
    options = dict(policy=deployment.get("runtime_policy", "adaptive"),
                   slots=c["slots_required"], memory_gib=c["mem_gib"],
                   decode_batch=deployment["decode_batch"], decode_thread=deployment["decode_thread"],
                   prefill_slice_layers=deployment["prefill_slice_layers"],
                   prefill_threads=deployment["prefill_threads"], attention_order=deployment["attention_order"])
    if live:
        options["capacity"] = c["max_seq"]
    if timed:
        options.update({key: controls[key] for key in _DYNAMIC})
    if engine == "gem5":
        options.update(private_l2=c["private_l2"], num_cores=c["cores"], pim_detail=True,
                       pim_cacheable_io=True, **{key: controls[key] for key in _DDR})
    return options


def apply_compiled_options(args):
    """Check the plan digest before deriving defaults, without reading 15 GB of weights twice."""
    from .framework import digest, read
    plan = args.bundle / "plan.json"
    manifest = read(args.bundle / "manifest.json")
    require(manifest.get("deployment_version") == 1 and digest(plan) == manifest["sha256"]["plan.json"],
            "expected an intact deployment bundle")
    d = read(plan)["deployment"]
    require(args.engine != "host", "deployment requires sde or gem5")
    source = (d["inputs"].get("profile") or {}).get("source", {})
    if isinstance(source, dict) and source.get("kind") == "gem5_grid_epoch" and d["selected"]["sample_count"]:
        degree = d.get("ffn_tensor_parallel", d["tensor_parallel"])
        grid = next(g for g in source["grids"] if g["ffn_tensor_parallel"] == degree)
        require(not getattr(args, "fast_zero_weights", False)
                and manifest["sha256"]["weights.bin"] == grid["weights_sha256"]
                and manifest["sha256"]["ace-gem5"] == grid["elf_sha256"]
                and manifest["sha256"]["ace-sde"] == grid["sde_sha256"], "grid training bundle changed")
        if args.engine == "gem5":
            from .framework import SE
            require(digest(args.simulator) == source["tools"]["gem5.fast"]
                    and digest(SE) == source["tools"]["se"], "grid simulator changed")
            args.stable_argv = True
    if "training" in d["inputs"]:
        from .framework import SE
        training = d["inputs"]["training"]
        require(not getattr(args, "fast_zero_weights", False), "cadence requires training weights")
        require(manifest["sha256"]["weights.bin"] == training["weights_sha256"] and
                manifest["sha256"]["ace-gem5"] == training["elf_sha256"], "cadence bundle changed")
        if args.engine == "gem5":
            require(digest(args.simulator) == training["tools"]["gem5.fast"]
                    and digest(SE) == training["tools"]["se"], "cadence simulator changed")
            args.stable_argv = True
    if args.engine != "gem5":
        require(all(getattr(args, key, None) is None for key in _DDR),
                "deployment DDR overrides require gem5")
    for key, value in runtime_options(d, args.engine, live=args.action == "serve",
                                      timed=args.action == "replay").items():
        specified = getattr(args, key, None)
        require(specified is None or specified == value,
                f"--{key.replace('_', '-')} conflicts with the compiled deployment")
        setattr(args, key, value)
    if args.action != "serve":
        from .replay import read_arrivals
        from .requests import read_requests
        loader = read_arrivals if args.action == "replay" else read_requests
        reqs = loader(args.requests, read(args.bundle / "config.json"), args.tokenizer)
        require(all(len(r["prompt"])+r["max_new_tokens"]-1 <= d["inputs"]["max_seq"] for r in reqs),
                "request exceeds deployment capacity")
