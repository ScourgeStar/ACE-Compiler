"""Read-only P8 training-window review. Run p8_collect --check first.

Use the original --against directory when the archive includes differences.
No guest is launched. Never enumerate the runs directory or select holdouts.
"""
import argparse
import json
import math
from pathlib import Path
import re

import p8_collect as collect
import p8_verify
from p8_capture import b, fx, require


def index(data):
    stage = data["stage"]
    profile = data["profile"]
    require((stage, profile) in {("A", "7b"), ("smoke", "tiny")}, "training reports only")
    expected = [s for s in fx.design(profile) if s["stage"] == stage]
    require(data["complete"] and not data["pending"] and data["specs"] == expected,
            "incomplete or unexpected case list")
    cfg, mem, win = fx.profile(profile)
    require(data["config"] == cfg and data["mapping"] == collect.cap.mapping(
        dict(window=win, mem_gib=mem)), "unexpected model or machine")
    cases = {s["case"]: s for s in expected}
    groups = {name: {} for name in cases}
    for r in data["rows"]:
        name, arm = r["case"], r["arm"]
        require(name in cases and arm in fx.MODES and arm not in groups[name], "unexpected/duplicate arm")
        spec = cases[name]
        work = p8_verify._work(spec, arm, data["config"])
        require(all(r[k] == work[k] for k in collect.WORK), "work mismatch")
        require(r["refresh_deadline_misses"] == 0 and
                r["gate_enabled"] == int(arm == "aware" and spec["gate"]), "refresh/gate mismatch")
        require(math.isfinite(r["roi_us"]) and r["roi_us"] > 0, "invalid ROI")
        groups[name][arm] = r
    for group in groups.values():
        require(group.keys() == fx.MODES.keys(), "missing arm")
        collect.equal_work(group)
    return groups


def savings(before, after):
    return 100 * (before - after) / before


def telemetry(folder, row, spec, data):
    # The checked receipt binds the exact guest bytes, including telemetry
    # that older p8_collect reports omit. Only read fixed, known paths.
    require(re.fullmatch(r"attempt-[0-9]+", row["attempt"]), "invalid attempt")
    path = folder / "runs" / spec["case"] / row["arm"] / row["attempt"]
    receipt = path / "receipt.json"
    require(b.digest(receipt) == row["receipt_sha256"], "different receipt")
    rec = b.read(receipt)
    inputs = rec["inputs"]
    require(rec["returncode"] == 0 and inputs["case"] == spec and inputs["arm"] == row["arm"]
            and inputs["arguments"] == fx.guest_args(spec, row["arm"], fx.profile(data["profile"])[2])
            and inputs["fixture"] == data["fixture_sha256"] and inputs["mapping"] == data["mapping"]
            and inputs["acquisition_sha256"] == data["acquisition_sha256"], "receipt inputs mismatch")
    binary = path / "guest.bin"
    require(b.digest(binary) == rec["sha256"]["guest.bin"], "different guest log")
    line, = [s for s in binary.read_text(encoding="utf-8").splitlines() if s.startswith("ACE_TP_JSON ")]
    raw = json.loads(line.split(" ", 1)[1])
    require(all(raw[k] == row[k] for k in ("gate_wait_us", "gate_enabled", "commands")),
            "guest row mismatch")
    ctrl = raw.get("p8_ctrl")
    item = dict(guest_sha256=rec["sha256"]["guest.bin"], c2=raw.get("c2"))
    if ctrl:
        require(ctrl["wait_tot_us"] == row["gate_wait_us"], "controller wait mismatch")
        # A counter identifies the release path. It does not establish why
        # earlier estimates, budgets or memory interference took their values.
        keys = ("cold_free", "total_bud", "recomp_p", "recomp_d", "final")
        paths = [k for k in keys if ctrl["rel"][k]]
        waits = [i + 1 for i, (_, _, w) in enumerate(ctrl["d_layers_us"]) if w > 0]
        item.update(release_counters=paths, last_wait_decode_layer_1based=max(waits, default=None),
                    p_layers_us=raw["p_layers_us"], controller=ctrl)
    return item


def review(data, runs=None, previous=None):
    groups = index(data)
    if previous is not None:
        old = index(previous)
        collect.compare(previous, data)
    result = {k: data[k] for k in ("stage", "scope", "elf_sha256", "fixture_sha256", "sources")}
    result.update(verified_rows=len(data["rows"]), other_attempts=data["other_attempts"], cases={})
    if previous is not None:
        result["prior_elf_sha256"] = previous["elf_sha256"]
    if runs:
        require(b.digest(runs / "fixture.json") == data["fixture_sha256"], "different fixture")
    for spec in data["specs"]:
        name = spec["case"]
        group = groups[name]
        s, i, a = (group[k]["roi_us"] for k in ("serial", "basic", "aware"))
        x, y = (group[k]["decode_us"] for k in ("basic", "aware"))
        item = dict(roi_us={k: r["roi_us"] for k, r in group.items()},
                    parallel_saved_pct=savings(s, i), gate_saved_pct=savings(i, a),
                    total_saved_pct=savings(s, a), gate_saved_us=i-a,
                    parallel_share_of_net_pct=100*(s-i)/(s-a) if s != a else None,
                    basic_decode_us=x, aware_decode_us=y, decode_increase_pct=-savings(x, y),
                    gate_wait_us=group["aware"]["gate_wait_us"],
                    receipt_sha256={k: r["receipt_sha256"] for k, r in group.items()})
        if previous is not None:
            item["vs_prior_saved_pct"] = {k: savings(old[name][k]["roi_us"], r["roi_us"])
                                           for k, r in group.items()}
        if runs:
            item["traces"] = {k: telemetry(runs, group[k], spec, data) for k in ("decode", "basic", "aware")}
        result["cases"][name] = item
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--runs", type=Path, help="fixture root with an audited runs/ subdirectory")
    ap.add_argument("--previous", type=Path)
    args = ap.parse_args()
    print(json.dumps(review(b.read(args.archive), args.runs, b.read(args.previous) if args.previous else None),
                     indent=2, allow_nan=False))
