"""Repeat a few timed jobs in a differently named tree to check path sensitivity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from compare import OPTIONS, read, replay, require, train, write
from experiments.calibration.roi import measure

JOBS = (("training/zero", "cross"), ("training/l0-gate", "cross"),
        ("shared", "serial"), ("staggered", "cross"), ("profiled", "cross"))


def rerun(src, dst, sim, job):
    name, mode = job
    config = dict(OPTIONS, policy=mode, stable_argv=True, simulator=sim)
    if name.startswith("training/"):
        config.update(slots=2, decode_batch=1)
    shutil.copytree(src/name/"model", dst/name/"model")
    replay(dst/name/"model", (src/name).parent/"input.json", dst/name/mode, **config)


def verify(src, dst):
    rows = []
    for name, mode in JOBS:
        a, b = [root/name/mode for root in (src, dst)]
        r = read(a/"result.json")
        require(r == read(b/"result.json"), f"replay differs for {name}/{mode}")
        old, new = (x/f"gem5-{mode}"/"gem5" for x in (a, b))
        for sim in (old, new):
            train.check_guest(sim)
        roi = measure(old, 4)
        require(roi == measure(new, 4), f"ROI differs for {name}/{mode}")
        rows.append(dict(case=name, policy=mode, ticks=roi["ticks"], output_sha256=r["output_sha256"],
                         simulator_sha256=r["simulator_sha256"]))
    write(dst/"repeat.json", rows)
    print(f"PASS {len(rows)} exact replay comparisons across directories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=train.SIM)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.out.resolve()
    if not args.audit:
        dst.mkdir(parents=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda job: rerun(src, dst, args.simulator, job), JOBS))
    verify(src, dst)
