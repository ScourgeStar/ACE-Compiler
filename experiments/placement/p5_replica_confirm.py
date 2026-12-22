"""Freeze four prebuilt H64 candidates and new inputs before any confirmatory run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p5_replica_windows as trial
from ace_compiler.framework import CURRENT, digest, open_bundle, read, require, run, write

bench, cache = trial.bench, trial.cache
CASES = ((1103, 6, 16), (2207, 14, 9), (3301, 8, 12), (4409, 10, 14), (5519, 12, 10))
LABELS = ("baseline", "measured", "byte_control", "guarded")
CAPTURE = [*bench.CAPTURE, "sde-serial/execution.json", "sde-cross/execution.json"]


def workload(seed, first, second):
    rng = random.Random(seed)
    return [dict(id=i+1, prompt=[rng.getrandbits(8) for _ in range(n)],
                 max_new_tokens=1 if i else 3) for i, n in enumerate((first, second))]


def design():
    profile = read(trial.PROFILE)
    validation = read(trial.VALIDATION)
    exploratory = read(trial.SUMMARY)
    trial.check(exploratory, profile, validation)
    locked = {}
    for label in LABELS:
        source = (exploratory["samples"]["train"] if label == "guarded"
                  else validation["splits"]["train"][label])
        locked[label] = {k: source[k] for k in ("masks", "replica_bytes", "elf")}
    cases = [dict(seed=s, lengths=[n, m], inputs=cache.fingerprint(workload(s, n, m)))
             for s, n, m in CASES]
    return dict(profile=cache.fingerprint(profile), validation=cache.fingerprint(validation),
                exploratory=cache.fingerprint(exploratory), candidates=locked, cases=cases,
                schedule=bench.SCHEDULE, primary="guarded", control="baseline",
                metric="paired_roi_ticks", selection=False)


def freeze(work, bundles):
    frozen = design()
    work.mkdir(parents=True)
    root = cache.experiment(work, "replica-confirm", __file__, [
        trial.PROFILE, trial.VALIDATION, trial.SUMMARY, bench.MODEL,
        Path(bench.__file__), Path(trial.__file__), Path(trial.study.__file__),
        Path(trial.archive.__file__), bench.ROOT / "tests/framework/oracle.py"])
    for i, label in enumerate(LABELS):
        source = bundles / ("windows" if label == "guarded" else "frozen") / label / "bundle"
        pkg = root / str(i) / "bundle"
        pkg.mkdir(parents=True)
        for name in (*CURRENT, "manifest.json"):
            shutil.copy2(source / name, pkg / name)
    for s, n, m in CASES:
        write(root / f"{s}.json", workload(s, n, m))
    write(root / "frozen.json", frozen)
    verify_frozen(root)
    return root


def verify_frozen(root):
    frozen = read(root / "frozen.json")
    profile = read(trial.PROFILE)
    meta = read(root / "provenance.json")
    require(frozen == design() and meta["tools"] == profile["tools"]
            and meta["files"]["experiments/placement/p5_replica_confirm.py"] == digest(Path(__file__)),
            "changed candidate, input, runner or toolchain")
    for i, label in enumerate(LABELS):
        cfg, plan, manifest = open_bundle(root / str(i) / "bundle")
        locked = frozen["candidates"][label]
        pl = plan["placement"]
        require(cfg == bench.config() and manifest["sha256"]["ace-gem5"] == locked["elf"]
                and manifest["sha256"]["weights.bin"] == profile["identity"]["weights"]
                and manifest["ace_opt_sha256"] == meta["tools"]["ace-opt"]
                and manifest["tail_tiles"] and manifest["fast_runtime"]
                and pl["masks"] == locked["masks"] and pl["replica_bytes"] == locked["replica_bytes"]
                and pl["policy"] == ("staggered" if label == "baseline" else "selective")
                and plan["layer_skew"] == plan["group_size"] == 2, "changed frozen bundle")
    for s, n, m in CASES:
        require(read(root / f"{s}.json") == workload(s, n, m), "changed trial input")
    print("Frozen design", cache.fingerprint(frozen), flush=True)
    return frozen


def task(root, seed, label):
    folder = root / str(LABELS.index(label))
    bundle = folder / "bundle"
    request, out = root / f"{seed}.json", folder / str(seed)
    key = dict(frozen=digest(root / "frozen.json"), provenance=digest(root / "provenance.json"),
               label=label, bundle=digest(bundle / "manifest.json"), workload=digest(request),
               seed=seed, schedule=bench.SCHEDULE)
    return bundle, request, out, key


def measure(root, seed, label):
    bundle, request, out, key = task(root, seed, label)
    if not cache.reuse(out, key, CAPTURE):
        run(bundle, request, out, **bench.SCHEDULE)
        cache.finish(out, key, CAPTURE)
    print("Verified", seed, label, flush=True)


def locate(work):
    roots = list(work.glob("experiment-*"))
    require(len(roots) == 1, "expected one experiment")
    return roots[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "measure"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--bundles", type=Path, help="retained P5 root with frozen/ and windows/")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.action == "freeze":
        if not args.bundles:
            parser.error("freeze requires --bundles")
        freeze(args.work, args.bundles)
        return
    root = locate(args.work)
    verify_frozen(root)
    meta = read(root / "provenance.json")
    require(all(digest(bench.ROOT / p) == h for p, h in meta["files"].items())
            and digest(cache.GEM5) == meta["tools"]["gem5.fast"]
            and digest(cache.SE) == meta["tools"]["se"], "changed measurement sources")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(measure, root, s, label) for s, _, _ in CASES for label in LABELS]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
