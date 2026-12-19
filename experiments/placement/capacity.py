"""Scan Qwen2.5-7B slot limits using the same planner as the inference runner.

Run python3 -B experiments/placement/capacity.py [--format markdown].
The search never allocates model weights, KV storage or simulated DRAM.
"""

import argparse
import json
from math import prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import prepare_batch
from ace_compiler.placement import plan_placement
from ace_compiler.weights import _specs, normalize_config


MEMORY_GIB = (32, 64)
KV_LENGTHS = (4096, 8192, 16384, 32768)
GENERATE = 128
DECODE_BATCH = 2


def slot_limit(cfg, plan, mem, length):
    # The last sampled ID does not enter KV. Use equal reserved KV lengths
    # across policies, including the Decode part of each request.
    prompt = [0] * (length - GENERATE + 1)
    kv_per_slot = (4 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"]
                   * cfg["head_dim"] * length)

    def probe(n):
        requests = [dict(id=i+1, prompt=prompt, max_new_tokens=GENERATE,
                         arrival_epoch=0, eos_token=None) for i in range(n)]
        try:
            layout = prepare_batch(cfg, requests, n, False, DECODE_BATCH, mem,
                                   placement=plan)
        except ValueError as exc:
            # Shape, profile, ABI and other configuration errors must be visible.
            if not str(exc).startswith(("addressed PIM needs ", "guest memory budget exceeded")):
                raise
            return None, str(exc)
        if (layout["slots"] != n or layout["kv_bytes"] != n * kv_per_slot
                or layout["capacity"] != length or layout["memory_gib"] != mem
                or layout["decode_batch"] != min(n, DECODE_BATCH)):
            raise ValueError("capacity scan disagrees with planner input or BF16 KV size")
        return layout, None

    # One PIM KV allocation per slot is mandatory, even with zero replicas.
    # For identical requests, admission is monotone in slot count.
    lo, hi = 0, (mem << 30) // kv_per_slot + 1
    best = None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        layout, _ = probe(mid)
        if layout is None:
            hi = mid
        else:
            lo, best = mid, layout
    _, reason = probe(lo + 1)
    if not reason:
        raise ValueError("slot bound failed to bracket the first rejected request")
    result = dict(memory_gib=mem, capacity=length, prompt_tokens=len(prompt),
                  kv_bytes_per_slot=kv_per_slot, slots=lo, fits=lo > 0,
                  effective_decode_batch=min(lo, DECODE_BATCH),
                  first_rejected_slots=lo+1, first_rejection=reason)
    for key in ("arena_bytes", "window_bytes", "host_estimate_bytes", "kv_bytes",
                "vector_bytes", "prefix_bytes"):
        result[key] = best.get(key) if best else None
    return result


def scan():
    cfg = normalize_config(json.loads((ROOT / "models/qwen2.5-7b.json").read_text()))
    full = plan_placement(cfg, "full")
    budget = full["projection_bytes"] // 4
    plans = dict(legacy=None, full=full, shared=plan_placement(cfg, "shared"),
                 staggered=plan_placement(cfg, "staggered"),
                 selective=plan_placement(cfg, "selective", budget))
    rows = []
    for name, plan in plans.items():
        for mem in MEMORY_GIB:
            for length in KV_LENGTHS:
                row = slot_limit(cfg, plan, mem, length)
                row.update(policy=name, replica_bytes=(plan or full)["replica_bytes"])
                rows.append(row)
    return dict(model=cfg["model_name"], precision="BF16", capture=False,
                checkpoint_bytes=sum(2 * prod(shape) for _, shape, _ in _specs(cfg)),
                capacity_only=True, max_new_tokens=GENERATE, decode_batch=DECODE_BATCH,
                projection_bytes=full["projection_bytes"], selective_budget_bytes=budget,
                selective_masks=plans["selective"]["masks"], rows=rows)


def markdown(report):
    lines = [
        f"按导出张量形状，单份 BF16 权重共 {report['checkpoint_bytes']:,} B"
        f"（{report['checkpoint_bytes']/1e9:.3f} GB）。其中可复制的七类投影占 "
        f"{report['projection_bytes']:,} B（{report['projection_bytes']/1e9:.3f} GB）。",
        "",
        "Qwen2.5-7B BF16 预算允许的最大常驻槽位数。每请求生成上限为 128，"
        "每轮最多两条 Decode，关闭结果捕获。列头表示每槽 KV 总行数，含生成阶段。"
        "“—”表示单槽也无法通过预检。该表仅反映容量规划。",
        "",
        "| 策略 | 总容量 GiB | CPU 投影副本 GiB | 4K | 8K | 16K | 32K |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for row in report["rows"]:
        key = (row["policy"], row["memory_gib"], row["replica_bytes"])
        groups.setdefault(key, {})[row["capacity"]] = str(row["slots"]) if row["fits"] else "—"
    for (name, mem, replica), slots in groups.items():
        label = "selective (25%)" if name == "selective" else name
        cells = " | ".join(slots[k] for k in KV_LENGTHS)
        lines.append(f"| {label} | {mem} | {replica / (1 << 30):.3f} | {cells} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    report = scan()
    print(markdown(report) if args.format == "markdown" else json.dumps(report, indent=2))
