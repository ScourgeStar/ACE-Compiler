"""Select a fixed K/B from whole, matched TP4 replay cohorts.

Only the measured Cross policy is eligible. Per-epoch costs diagnose why a
candidate won. They do not approximate a new service stream with different
queueing, arrivals or batch composition.
"""
from collections import Counter
import math
import re

from .deployment import _key, _layout, _reservation, slot_capacity
from .framework import require
from .placement import _integer, compile_adaptive_policy, plan_placement


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _check_case(case, depth, slots, total, design):
    k = _integer(case["k"], "slice layers", 1)
    b = _integer(case["batch"], "decode batch", 1)
    require(k <= depth and 1 <= b < slots and _sha(case["schedule_sha256"]), "invalid slice or batch")
    a, c = case["serial"], case["cross"]
    samples = case["samples"]
    counts = case["batch_histogram"]
    require(set(counts) <= {str(i) for i in range(1, b+1)}
            and sum(int(i)*_integer(n, "batches", 1) for i, n in counts.items()) == total-slots
            and c["commands"] == depth*(7*sum(counts.values()) + 8*(total-slots)),
            "inconsistent Decode batches or commands")
    require(isinstance(samples, list) and samples and len(samples) == c["dispatch_windows"] == c["paired_steps"]
            and a["dispatch_windows"] == a["paired_steps"] == 0 and a["commands"] == c["commands"]
            and a["matrix_ops"] == c["matrix_ops"] and a["pim_macs"] == c["pim_macs"],
            "unmatched serial/cross work")
    require(c["matrix_ops"] > 0 and c["pim_macs"] > 0, "empty workload")
    prev = -1
    for s in samples:
        require(prev < s["epoch"] and 1 <= s["rows"] <= 64 and 1 <= s["batch"] <= b
                and 0 <= s["begin"] < depth and not s["begin"] % k and s["end"] == min(depth, s["begin"]+k)
                and 1 <= s["kv"] <= design["capacity"], "invalid paired epoch")
        prev = s["epoch"]
    require(max(s["batch"] for s in samples) == b, "unexercised batch cap")
    require(Counter(str(s["batch"]) for s in samples) <= Counter(counts),
            "paired batch frequency exceeds total")
    for mode, timing in (("serial", a), ("cross", c)):
        require(_sha(timing["receipt_sha256"]) and timing["policy"] == mode
                and timing["refresh_misses"] == 0 and 0 < timing["max_quantum_ns"] < 3900
                and 0 <= _integer(timing["good_requests"], "good requests") <= slots,
                "invalid timing or refresh counters")
        elapsed = _integer(timing["elapsed_ns"], "elapsed ns", 1)
        # With fewer than 100 requests the nearest-rank P99 is the maximum.
        require(all(0 < timing[name] <= elapsed for name in ("ttft_p99_ns", "tpot_p99_ns", "itl_p99_ns")),
                "invalid tail latency")
        passed = (timing["ttft_p99_ns"] <= design["ttft_ns"] and timing["tpot_p99_ns"] <= design["tpot_ns"])
        require(passed == (timing["good_requests"] == slots), "inconsistent SLO result")
        require(math.isclose(timing["tokens_per_second"], total*1e9/elapsed)
                and sum(_integer(s[mode+"_ns"], "epoch ns", 1) for s in samples) <= elapsed,
                "inconsistent elapsed time")
    require(math.isclose(case["speedup"], a["elapsed_ns"]/c["elapsed_ns"]), "inconsistent speedup")
    return dict(k=k, batch=b, good_requests=c["good_requests"], elapsed_ns=c["elapsed_ns"],
                ttft_p99_ns=c["ttft_p99_ns"], tpot_p99_ns=c["tpot_p99_ns"], itl_p99_ns=c["itl_p99_ns"],
                source="matched-service-cohort", modeled_policy="cross", grid="1x4", placement="shared")


def validate_cohort(cfg, data, design, *, split):
    """Validate the portable portion of a raw-receipt audit for the TP4 fixture."""
    require(data["kind"] == "matched_service_epochs" and data["version"] == 1
            and data["model_sha256"] == _key(cfg) and data["split"] == split, "wrong model or cohort")
    require(design["version"] == 1 and design["model_sha256"] == data["model_sha256"]
            and design["train"]["workload_sha256"] != design["test"]["workload_sha256"]
            and design[split]["workload_sha256"] == data["workload_sha256"]
            and design[split]["total_tokens"] == data["total_tokens"]
            and 0 < _integer(design["capacity"], "capacity") <= cfg["max_position_embeddings"]
            and _integer(design["ttft_ns"], "TTFT", 1) and _integer(design["tpot_ns"], "TPOT", 1),
            "cohort differs from experiment design")
    for name in ("workload", "summary", "provenance", "elf", "weights", "tokens"):
        require(_sha(data[name+"_sha256"]), "missing cohort identity")
    require(all(_sha(data["tools"][name]) for name in ("gem5.fast", "se")), "missing platform identity")
    ref = data["reference"]
    require(ref["tensor_parallel"] == 4 and ref["greedy_match"] is True
            and all(0 <= v < ref["atol"] <= 0.01 for v in (ref["max_abs_kv"], ref["max_abs_logits"])),
            "failed TP4 functional reference")
    spec = data["execution"]
    slots = _integer(spec["slots"], "slots", 2)
    total = _integer(data["total_tokens"], "tokens", slots)
    require(slots == design["slots"] < 100 and spec["placement"] == "shared" and spec["grid"] == "1x4"
            and spec["decode_thread"] is True and spec["rows"] == 64
            and spec["max_seq"] == cfg["max_position_embeddings"], "unsupported cohort execution")
    require(data["hardware"] == dict(cores=5, private_l2=True, dram="ddr5_4ch", memory_gib=2,
            pim_detail=True, quantum_divisor=8, cacheable_io=True), "unsupported cohort platform")
    rows = [_check_case(case, cfg["num_hidden_layers"], slots, total, design) for case in data["cases"]]
    keys = {(r["k"], r["batch"]) for r in rows}
    expected = {(k, b) for k in design["slice_layers"] for b in design["batch_caps"]}
    require(keys == expected and len(keys) == len(rows) > 1,
            "missing or duplicate cadence candidates")
    work = {(case["cross"]["matrix_ops"], case["cross"]["pim_macs"]) for case in data["cases"]}
    receipts = {case[p]["receipt_sha256"] for case in data["cases"] for p in ("serial", "cross")}
    require(work == {(design[split]["matrix_ops"], design[split]["pim_macs"])}
            and len(receipts) == 2*len(rows), "work changed or duplicate timing receipt")
    return rows


def fit_cadence(cfg, training, design):
    """Use full-cohort SLO attainment as a hard constraint, then minimize makespan."""
    try:
        rows = validate_cohort(cfg, training, design, split="train")
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid matched training cohort") from exc
    slots = training["execution"]["slots"]
    feasible = [r for r in rows if r["good_requests"] == slots]
    require(feasible, "no measured Cross cadence meets all training SLOs")
    best = min(feasible, key=lambda r: (r["elapsed_ns"], r["k"], r["batch"]))
    k, b = best["k"], best["batch"]
    pl = plan_placement(cfg, "shared")
    # Bound the reservation by the actual KV extent of this fixed-size fixture.
    capacity = design["capacity"]
    args = dict(decode_batch=b, prefill_slice_layers=k, prefill_threads=4, tensor_parallel=4,
                fast_runtime=True, capture=True)
    layout = _layout(cfg, pl, 2, [_reservation(capacity, capacity)]*slots, slots, **args)
    maximum = slot_capacity(cfg, pl, 2, capacity, generation=capacity, **args)
    return dict(version=1, model_sha256=_key(cfg), decision_reason="all_good_then_min_elapsed_cross",
                inputs=dict(training=training, design=design, slots_required=slots, max_seq=capacity, mem_gib=2,
                            private_l2=True, cores=5, capture=True),
                cores=5, prefill_threads=4, tensor_parallel=4, prefill_grid="1x4",
                attention_order="fused", decode_thread=True, prefill_slice_layers=k, decode_batch=b,
                placement=pl, replica_bytes=0, adaptive_policy=compile_adaptive_policy(cfg, pl),
                estimated_max_slots=maximum, slots_sufficient=maximum >= slots, capacity_only=False,
                host_bytes=layout["host_estimate_bytes"], window_bytes=layout["window_bytes"],
                runtime_policy="cross", selected=best, candidates=rows)
