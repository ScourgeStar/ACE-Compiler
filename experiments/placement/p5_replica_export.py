"""Audit the H64 replica interventions and gate the chosen mask on held-out work."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_replica_profile as study
from ace_compiler.dispatch import has_pool_partner, pool_windows
from ace_compiler.framework import read, require, write


LABELS = ("baseline", "measured", "byte_control")


def _check_work(split, work):
    cfg = study.bench.config()
    reqs = study.normalize_requests(study.bench.workload(split), cfg)
    # The gem5 captures were written on Linux with framework.write (LF).
    request_hash = hashlib.sha256((json.dumps(reqs, indent=2) + "\n").encode()).hexdigest()
    n, m = [len(r["prompt"]) for r in reqs]
    events = [[0, 1, 0, n], [1, 1, 0, n], [2, 2, 1, m], [3, 2, 1, m]]
    expected = study.cache.fingerprint([events, [[0, 2], [2, 4]] * 2, [[], [], [1], [1]]])
    # Two Decode steps apply every BF16 projection once each, then QK and PV
    # at active lengths n+1 and n+2 on every layer.
    projection_macs = study.plan_placement(cfg, "shared")["projection_bytes"]
    attention_macs = 2 * cfg["hidden_size"] * cfg["num_hidden_layers"] * (2*n+3)
    require(work["requests"] == request_hash and work["events"] == expected
            and work["chunks"] == 2 and work["commands"] == 88 and work["matrix_ops"] == 9216
            and work["pim_macs"] == projection_macs + attention_macs, "wrong H64 workload")


def _check_dispatch(row, sizes):
    masks = row["masks"]
    require(len(masks) == 4 and all(type(m) is int and 0 <= m < 128 for m in masks)
            and row["replica_bytes"] == sum(size for mask in masks
                for j, size in enumerate(sizes) if mask & (1 << j)), "wrong replica footprint")
    # G=K=2. Partial replicas in the upper pool use both channel pairs.
    plan = dict(layers=4, placement=dict(masks=masks), layer_channels=[3, 3, 12, 12])
    paired = [p for p in (0, 2) if has_pool_partner(plan, p, p+2)]
    windows = sum(1 for p in paired for _ in pool_windows(plan, p, p+2))
    require(row["paired_steps"] == len(paired) and row["dispatch_windows"] == windows
            and 0 <= row["overlap_ticks"] <= row["roi_ticks"], "wrong dispatch evidence")


def check(profile, validation):
    """Rebuild every derived figure from compact observations, independently of gem5."""
    ident, work = profile["identity"], profile["work"]
    require(ident["model"] == study.cache.fingerprint(study.bench.config())
            and ident["schedule"] == study.cache.fingerprint(study.bench.SCHEDULE)
            and validation["profile"] == study.cache.fingerprint(profile),
            "wrong model, schedule or validation source")
    training = {}
    for row in profile["training"]:
        sample = dict(row, identity=ident, work=work)
        key = sample.pop("layer"), sample.pop("mask")
        require(key not in training, "duplicate sample")
        training[key] = sample
    rebuilt = study.fit(training, profile["layers"], profile["budget_bytes"])
    require(all(profile[k] == v for k, v in rebuilt.items()), "unreproducible training profile")
    groups = validation["splits"]
    observations = {}
    derived = ("predicted_ns_per_chunk", "observed_ns_per_chunk", "residual_ns_per_chunk", "speedup")
    for label in LABELS:
        observations[label] = {}
        for name, data in groups.items():
            sample = {k: v for k, v in data[label].items() if k not in derived}
            observations[label][name] = dict(sample, identity=ident, work=data["work"])
    require(study.validate(profile, observations)["splits"] == groups, "stale validation figures")
    for split, group in groups.items():
        _check_work(split, group["work"])
        require(all(group[label]["elf"] == groups["train"][label]["elf"] for label in LABELS),
                "changed validation binary")
    probes = validation.get("fixed_train_probes", [])
    if probes:
        require([r["masks"] for r in probes] == [[0, 6, 0, 0], [0, 24, 0, 0]], "wrong probes")
        for row in probes:
            sample = {k: v for k, v in row.items() if k not in derived}
            full = dict(sample, identity=ident, work=work)
            require(study.compare(profile, training[1, 0], full) == row, "stale probe")
    rows = [*training.values(), *probes, *(r for series in observations.values() for r in series.values())]
    sizes = study.plan_placement(study.bench.config(), "shared")["matrix_bytes"]
    for row in rows:
        _check_dispatch(row, sizes)
    require(all(0 <= r["max_abs_logits"] < 0.01 and 0 <= r["max_abs_kv"] < 0.01
                and 0 < r["max_quantum_ticks"] < r["roi_ticks"] and not r["refresh_misses"]
                and r["kv_visibility_ticks"] > 0 and r["rank_jobs"] > 0 for r in rows),
            "invalid numerical or DDR evidence")
    return len(rows)


def choose_train(train):
    """Rank actual combinations only. The zero-replica control wins ties."""
    require(train["work"]["split"] == "train", "training combinations required")
    return min(LABELS, key=lambda label: (train[label]["roi_ticks"], train[label]["replica_bytes"]))


def decision(profile, validation):
    """Validate once. A rejected winner reverts to baseline without re-ranking."""
    count = check(profile, validation)
    train, holdout = (validation["splits"][s] for s in ("train", "holdout"))
    candidate = choose_train(train)
    accepted = holdout[candidate]["roi_ticks"] < holdout["baseline"]["roi_ticks"]
    selected = candidate if accepted else "baseline"
    return dict(profile=validation["profile"], validation=study.cache.fingerprint(validation),
                rows=count, train_winner=candidate, holdout_passed=accepted, selected=selected,
                masks=train[selected]["masks"], replica_bytes=train[selected]["replica_bytes"],
                build_options=study.options_for(profile, selected))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", type=Path, default=HERE/"p5_replica_profile.json")
    ap.add_argument("--validation", type=Path, default=HERE/"p5_replica_validation.json")
    ap.add_argument("--out", type=Path, help="new directory for the decision and candidate scores")
    args = ap.parse_args()
    profile, validation = read(args.profile), read(args.validation)
    result = decision(profile, validation)
    print("Verified compact experiment rows", result["rows"])
    print("Train winner", result["train_winner"], "selected", result["selected"])
    if args.out:
        args.out.mkdir(parents=True)
        write(args.out/"config.json", study.bench.config())
        write(args.out/"decision.json", result)
        write(args.out/"candidate_benefits.json", profile["benefits"])
        write(args.out/"scope.json", {k: profile[k] for k in
              ("identity", "work", "schedule", "layers", "budget_bytes", "matrix_order")})


if __name__ == "__main__":
    main()
