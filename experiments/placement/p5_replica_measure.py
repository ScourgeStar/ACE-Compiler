"""Fixed-schedule, matched gem5 measurements of BF16 projection replica masks.

An integer mask selects matrices Q, K, V, O, Gate, Up, Down on one layer.
The default sweep uses zero and seven one-bit masks. The validation split is
measured separately after freezing the budget decision. All captures include
SDE, the NumPy reference and a gem5 O3 run under identical verification flags.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(Path(__file__).resolve().parent)]
from ace_compiler.framework import build, digest, open_bundle, read, require, run, write
from ace_compiler.placement import MATRICES
from ace_compiler.weights import normalize_config
import p4_provenance as cache


SCHEDULE = dict(slots=2, policy="cross", engine="gem5", verify=True,
                decode_batch=1, memory_gib=2, pim_detail=True, pim_quantum_divisor=8,
                pim_cacheable_io=True, num_cores=2, private_l2=True, prefill_threads=1,
                decode_thread=True, prefill_slice_layers=2)
SINGLES = tuple(1 << i for i in range(len(MATRICES)))
MODEL = ROOT / "models/qwen-tiny-cross.json"
CAPTURE = ["result.json", "requests.json", "oracle.json",
           "sde-serial/actual.bin", "sde-cross/actual.bin",
           "gem5-cross/actual.bin", "gem5-cross/execution.json",
           "gem5-cross/gem5/summary.json", "gem5-cross/gem5/stats.txt",
           "gem5-cross/gem5/config.ini"]


def config():
    return normalize_config(dict(read(MODEL), model_name="P5-replica-H64-L4", hidden_size=64,
                                 head_dim=16, intermediate_size=128, num_hidden_layers=4))


def workload(split):
    require(split in ("train", "holdout"), "unknown split")
    lengths, offset = ((6, 16), 5) if split == "train" else ((14, 9), 73)
    return [dict(id=i+1, prompt=[(offset+17*j+7*i) % 256 for j in range(n)],
                 max_new_tokens=3 if i == 0 else 1) for i, n in enumerate(lengths)]


def build_options(layer, mask):
    require(type(layer) is int and 0 <= layer < 4, "invalid layer")
    require(type(mask) is int and 0 <= mask <= 127, "invalid seven-bit mask")
    options = dict(group_size=2, layer_skew=2, fast_runtime=True, tail_tiles=True)
    if not mask:
        return dict(options, placement="staggered")
    # Nonzero entries merely force the measurement mask. They are never used
    # to derive net benefits. The analysis uses actual ROI deltas instead.
    scores = [[0]*7 for _ in range(4)]
    scores[layer] = [(mask >> m) & 1 for m in range(7)]
    bytes_per_projection = [8192, 4096, 4096, 8192, 16384, 16384, 16384]
    size = sum(n*bit for n, bit in zip(bytes_per_projection, scores[layer]))
    return dict(options, placement="selective", replica_budget_bytes=size, benefits=scores)


def measure(folder, layer, split, mask):
    case = folder / f"layer{layer}_mask{mask:03}"
    package = case / "bundle"
    inputs = dict(provenance=digest(folder/"provenance.json"),
                  config=digest(folder/"config.json"), options=build_options(layer, mask))
    if not cache.reuse(package, inputs, ["manifest.json"]):
        build(folder/"config.json", None, package, **inputs["options"])
        cache.finish(package, inputs, ["manifest.json"])
    cfg, plan, _ = open_bundle(package)
    require(cfg == config() and plan["placement"]["masks"] ==
            [mask if i == layer else 0 for i in range(4)], "wrong measurement plan")
    req = folder / f"{split}.json"
    task = dict(bundle=digest(package/"manifest.json"), workload=digest(req), schedule=SCHEDULE,
                split=split, layer=layer, mask=mask)
    out = case / split
    if not cache.reuse(out, task, CAPTURE):
        run(package, req, out, **SCHEDULE)
        cache.finish(out, task, CAPTURE)
    summary = read(out/"gem5-cross/gem5/summary.json")
    print(f"{split} layer={layer} mask={mask} ROI={summary['roi_us']:.4f} us", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--split", choices=("train", "holdout"), default="train")
    ap.add_argument("--masks", type=int, nargs="+", default=[0, *SINGLES])
    ap.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = ap.parse_args()
    if len(set(args.masks)) != len(args.masks):
        ap.error("use distinct masks")
    for m in args.masks:
        build_options(args.layer, m)
    folder = cache.experiment(args.out, "replica", __file__, [MODEL, ROOT/"tests/framework/oracle.py"])
    print(folder, flush=True)
    for name, value in (("config", config()), (args.split, workload(args.split))):
        p = folder / f"{name}.json"
        if p.exists():
            require(read(p) == value, "changed experiment input")
        else:
            write(p, value)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(measure, folder, args.layer, args.split, m) for m in args.masks]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
