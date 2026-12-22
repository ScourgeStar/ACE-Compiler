"""Post-hoc H64 window-preserving candidate. Never update the frozen P5 winner."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_replica_export as archive
import p5_replica_profile as study
from ace_compiler.framework import build, digest, read, require, run, write
from ace_compiler.replica_windows import conservative_plan

bench, cache = study.bench, study.cache
PROFILE = HERE / "p5_replica_profile.json"
VALIDATION = HERE / "p5_replica_validation.json"
SUMMARY = HERE / "p5_replica_windows.json"


def candidate(profile):
    """This function has no input from the held-out observations."""
    cfg = bench.config()
    original = study.plan_placement(cfg, "selective", profile["budget_bytes"],
                                    profile["benefits"], group_size=2, layer_skew=2)
    require(original["masks"] == profile["measured"]["masks"], "changed unconstrained mask")
    safe = conservative_plan(cfg, original, bench.SCHEDULE["prefill_slice_layers"])
    require(safe["masks"] != original["masks"] and safe["replica_bytes"], "no new candidate")
    return safe


def capture(work, profile, replay):
    pl = candidate(profile)
    if replay:
        roots = list((work / "raw").glob("experiment-*"))
        require(len(roots) == 1, "expected one retained experiment")
        root = roots[0]
    else:
        work.mkdir(parents=True)
        root = cache.experiment(work / "raw", "replica-windows", __file__, [
            PROFILE, Path(bench.__file__), Path(study.__file__), bench.MODEL,
            bench.ROOT / "tests/framework/oracle.py"])
    meta = read(root / "provenance.json")
    require(meta["tools"] == profile["tools"] and meta["runner"] == Path(__file__).name
            and meta["files"]["experiments/placement/p5_replica_windows.py"] == digest(Path(__file__)),
            "wrong measurement driver or toolchain")
    options = dict(study.options_for(profile, "measured"), benefits=pl["benefits"])
    # Keep the same path length as the original frozen/measured trial.
    folder = work / "guarded"
    package = folder / "bundle"
    key = dict(provenance=digest(root / "provenance.json"), profile=cache.fingerprint(profile),
               options=options)
    if not replay:
        write(root / "config.json", bench.config())
        build(root / "config.json", None, package, **options)
        cache.finish(package, key, ["manifest.json"])
    require(cache.reuse(package, key, ["manifest.json"]), "missing candidate bundle")
    samples = {}
    for split in ("train", "holdout"):
        request = work / f"{split}.json"
        if not replay:
            write(request, bench.workload(split))
        out = folder / split
        task = dict(profile=key["profile"], label="window_preserving")
        inputs = dict(bundle=digest(package / "manifest.json"), workload=digest(request),
                      schedule=bench.SCHEDULE, split=split, **task)
        if not replay:
            run(package, request, out, **bench.SCHEDULE)
            cache.finish(out, inputs, bench.CAPTURE)
        samples[split] = study.verify(root, package, out, request, split=split, task=task, options=options)
        print(split, samples[split]["roi_ticks"], flush=True)
    return dict(exploratory=True, profile=key["profile"], provenance=key["provenance"],
                revision=meta["revision"], dirty=meta["dirty"], tools=meta["tools"],
                sources={p: h for p, h in meta["files"].items() if "replica_windows.py" in p},
                placement=pl, samples=samples)


def check(data, profile, validation):
    archive.check(profile, validation)
    pl = candidate(profile)
    require(data["exploratory"] is True and data["profile"] == cache.fingerprint(profile)
            and data["placement"] == pl and data["tools"] == profile["tools"],
            "stale exploratory candidate")
    sizes = pl["matrix_bytes"]
    samples = data["samples"]
    require(set(samples) == {"train", "holdout"}
            and samples["train"]["elf"] == samples["holdout"]["elf"], "changed candidate ELF")
    deltas = {}
    for split, row in samples.items():
        group = validation["splits"][split]
        # The candidate is a new build. Check the common model, weights, schedule,
        # hardware and work independently of the two source-tree identities.
        require(row["identity"] == dict(profile["identity"], provenance=data["provenance"])
                and row["work"] == group["work"] and row["masks"] == pl["masks"]
                and row["replica_bytes"] == pl["replica_bytes"], "unmatched candidate evidence")
        archive._check_dispatch(row, sizes)
        base = group["baseline"]
        require(row["paired_steps"] == base["paired_steps"]
                and row["dispatch_windows"] == base["dispatch_windows"]
                and 0 <= row["max_abs_logits"] < 0.01 and 0 <= row["max_abs_kv"] < 0.01
                and 0 < row["max_quantum_ticks"] < row["roi_ticks"] and not row["refresh_misses"]
                and row["kv_visibility_ticks"] == base["kv_visibility_ticks"]
                and row["rank_jobs"] == base["rank_jobs"], "invalid numerical or DDR evidence")
        deltas[split] = (base["roi_ticks"] - row["roi_ticks"]) / (1000 * row["work"]["chunks"])
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="new work directory, or retained data for --recheck")
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--out", type=Path, help="new summary for measurement or existing summary to check")
    args = parser.parse_args()
    if args.recheck and not args.work:
        parser.error("--recheck requires --work")
    if args.work and not args.recheck and (not args.out or args.out.exists()):
        parser.error("measurements require a new --out path")
    dest = args.out or SUMMARY
    profile = read(PROFILE)
    data = capture(args.work, profile, args.recheck) if args.work else read(dest)
    deltas = check(data, profile, read(VALIDATION))
    if args.recheck:
        require(data == read(dest), "changed exploratory summary")
    elif args.work:
        write(dest, data)
    print("Exploratory mask", data["placement"]["masks"], "savings in ns/chunk", deltas)


if __name__ == "__main__":
    main()
