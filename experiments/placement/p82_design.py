"""Generate a *proposal* for training diagnostics, never a launch command.

B0 uses the five original P8 B inputs. B1/B2/B4 need a new fixture.
B3 needs a queue driver. Nothing here selects a held-out measurement.
"""
from collections import Counter
import json

import p8_analysis
from p8_collect import WORK, require
import p8_fixture
import p8_verify

CFG = p8_fixture.profile("7b")[0]
ARMS = ("prefill", "decode", "serial", "basic", "aware")


def spec(name, pos, lanes, start=0, m=64):
    return dict(stage="training_extension", case=name, valid=m, padded_m=m,
                pos=pos, p_start=start, p_layers=4, d_layers=28, groups=1,
                batch=len(lanes), input_kv=lanes, gate=pos >= 128)


def work(case):
    w = p8_verify._work(case, "basic", CFG)
    return {k: w[k] for k in WORK}


def ring(case, stride):
    """FP32 slots for Qwen GQA. Preserve physical placement at both logical caps."""
    def align(n):
        return (n + 15) // 16 * 16

    b, h, f = case["batch"], CFG["hidden_size"], CFG["intermediate_size"]
    k, dh = CFG["num_key_value_heads"], CFG["head_dim"]
    g = CFG["num_attention_heads"] // k
    require(stride >= max(max(case["input_kv"]) + 1, case["pos"] + case["valid"])
            and stride % 2 == 0, "invalid KV stride")
    qkv = align(b*h) + 2*align(b*k*dh)
    gu = 2*align(b*f)
    qk = b*k*align(g*stride)
    pv = b*k*align(g*dh)
    used = k*sum(align(g*(n+1)) for n in case["input_kv"])
    return dict(stride=stride, physical_fp32=max(qkv, gu, qk+pv),
                legacy_fp32=max(qkv, gu, qk, pv), used_fp32=used, pv_fp32=pv)


def design():
    jobs = []

    def add(group, case, arms=ARMS, **config):
        for arm in arms:
            flags = dict(config)
            if arm == "prefill" and "expected_stream" in flags:
                flags["expected_stream"] = None
            jobs.append(dict(id=f"{group}/{case['case']}/{arm}", group=group,
                             spec=case, arm=arm, **flags))

    for s in p8_analysis.cases():
        if s["stage"] == "B":
            add("B0", s, driver="existing_p8")

    # Equal mean, per-lane lengths congruent mod 32, both permutations.
    uniform = spec("equal", 704, [1225, 1225], start=24)
    for name, lanes in (("equal", [1225, 1225]), ("spread", [1129, 1321]),
                        ("reverse", [1321, 1129])):
        s = spec(name, 704, lanes, start=24)
        r = ring(s, 1536)
        require(work(s) == work(uniform) and r == ring(uniform, 1536), "unequal B1 work")
        add("B1", s, driver="fixed_stride", ring=r, logical_fp32=r["physical_fp32"],
            defer_pv=False, expected_stream=True)

    for name, pos, kv in (("moderate", 448, 1280), ("long", 960, 4032)):
        for cap in ("legacy", "physical"):
            s = spec(f"{name}_{cap}", pos, [kv, kv])
            r = ring(s, (max(pos+64, kv+17)+64) & ~1)
            limit = r[cap+"_fp32"]
            stream = limit >= r["used_fp32"] + r["pv_fp32"]
            require(stream == (cap == "physical"), "not a streaming contrast")
            add("B2", s, ("decode", "basic", "aware"), driver="logical_ring_cap",
                ring=r, logical_fp32=limit, defer_pv=False, expected_stream=stream)

    # The existing stage model starts spilling only above 1024 rows.
    for pos in (896, 1216, 1984):
        add("B4", spec(f"prefix_{pos}", pos, [1280, 1280]), driver="extended_training",
            kv_bytes_per_core=(pos+64)*CFG["head_dim"]*4, kv_stride=2112)

    # Each policy must drain the exact same episode. At K=8 there is one
    # matching opportunity plus three unmatched decode steps. All are timed.
    for name, m, pos, lanes in (("wide", 64, 448, [2048]*4), ("m16", 16, 256, [1280]*2)):
        episode = dict(case=name, valid=m, pos=pos, p_start=0, p_layers_total=8,
                       input_kv=lanes, decode_steps=4, layers_per_decode_step=28,
                       batch=len(lanes), k_candidates=[2, 4, 8], drain=True,
                       forced_tokens="identical across policies, no early retirement",
                       permutation_control="rotate QKV, attention, O and FFN cost features by one "
                                           "stage within each layer, preserving legality and shape")
        fixed = [f"k{k}_{mode}" for k in episode["k_candidates"] for mode in ("basic", "aware")]
        add("B3", episode, ["serial", *fixed, "queue_only", "profile", "profile_permuted"],
            driver="multi_epoch_replay", phase_cost_included=True)

    counts = Counter(j["group"] for j in jobs)
    require(len({j["id"] for j in jobs}) == len(jobs), "duplicate run ID")
    rejected = work(spec("original_spread", 704, [1141, 1309], start=24))
    return dict(status="proposal_only", counts=dict(counts), total=len(jobs),
                original_b1_minus_uniform_ticks=rejected["coherence_ticks"]-work(uniform)["coherence_ticks"],
                b1_common_joint_work=work(uniform), jobs=jobs)


if __name__ == "__main__":
    print(json.dumps(design(), indent=2))
