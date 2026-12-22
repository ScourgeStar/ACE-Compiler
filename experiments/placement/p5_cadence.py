"""Equal-work 28-layer K/B controls. Run preflight before any timed measurement.

The model preserves depth, uses a reduced width and MHA, and has no checkpoint.
All arrivals are simultaneous. The first four generation lengths are chosen
so all four decoders remain ready when request 5 starts even at K=2.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "python")]
import bench_p4_cadence_azure as bench
import p4_provenance as cache
from ace_compiler.framework import build, digest, open_bundle, read, require, run, write

CONFIG = dict(bench.MODEL_8L_TP4, model_name="Depth28-H128-MHA-TP4", hidden_size=128,
              num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=28,
              intermediate_size=128, max_position_embeddings=256)
BUNDLE = "shared_t4"
OPTIONS = dict(placement="shared", tensor_parallel=4)
BUILD_FILES = ["manifest.json", "config.json", "plan.json", "ace-gem5", "ace-sde", "ace-host", "weights.bin"]
# SLOs for this fixture are diagnostic, never a 7B service claim.
TTFT, TPOT = 50_000_000, 3_000_000


def workload(split):
    """Synthetic, distinct cohorts. All prompts fit a single M64 chunk."""
    if split == "train":
        lengths, outputs, seed = [8, 16, 23, 32, 64], [48, 34, 20, 6, 1], 19
    elif split == "test":
        lengths, outputs, seed = [14, 19, 31, 38, 53], [51, 36, 21, 9, 2], 37
    else:
        raise ValueError("unknown cohort")
    return [dict(id=i, prompt=[(seed*j + 11*i + (j*j % 97)) % 256 for j in range(n)],
                 max_new_tokens=g, arrival_ns=0)
            for i, (n, g) in enumerate(zip(lengths, outputs), 1)]


def controls(split):
    return [(f"{split}_k{k}_b{b}_{policy}", k, b, policy)
            for k in (2, 4) for b in (3, 4) for policy in ("serial", "cross")]


def prepare(root, split):
    cfg_path, bundle = root/"config.json", root/f"bundle_{BUNDLE}"
    source = root/f"{split}.json"
    for path, obj in ((cfg_path, CONFIG), (source, workload(split))):
        if path.exists():
            require(read(path) == obj, "changed fixture input")
        else:
            write(path, obj)
    args = dict(provenance=digest(root/"provenance.json"), config=digest(cfg_path), build=OPTIONS)
    if not cache.reuse(bundle, args, BUILD_FILES):
        build(cfg_path, None, bundle, fast_runtime=True, tail_tiles=True, **OPTIONS)
        cache.finish(bundle, args, BUILD_FILES)
    open_bundle(bundle)
    # Capture full logits and KV on SDE. The batch API takes logical arrivals.
    check = root/f"functional_{split}"
    reqs = [dict(id=r["id"], prompt=r["prompt"], max_new_tokens=r["max_new_tokens"]) for r in workload(split)]
    inputs = dict(bundle=digest(bundle/"receipt.json"), workload=cache.fingerprint(reqs))
    files = ["result.json", "oracle.json", "sde-cross/actual.bin", "sde-serial/actual.bin"]
    if not cache.reuse(check, inputs, files):
        plain = root/f"plain_{split}.json"
        write(plain, reqs)
        ref = run(bundle, plain, check, engine="sde", slots=5, decode_batch=4, verify=True,
                  prefill_threads=4, decode_thread=True, prefill_slice_layers=2)
        require(ref["verified"] and ref["reference"]["greedy_match"], "failed SDE preflight")
        cache.finish(check, inputs, files)
    return bundle, source


def measure(root, split, bundle, source, selection, jobs):
    cases = cache.select([(root, tag, split, bundle, BUNDLE, "1x4", 5, 4, True, "fused", k,
                           policy, source, TTFT, TPOT, 5, b)
                          for tag, k, b, policy in controls(split)], selection)
    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(bench.run_one, case): case for case in cases}
        for f in as_completed(futures):
            case = futures[f]
            try:
                row = f.result()
                rows.append(dict(row, batch=case[-1]))
                print(row["tag"], row["elapsed_ms"], "ms", flush=True)
            except Exception as exc:
                failed.append(case[1])
                print("FAILED", case[1], exc, file=sys.stderr, flush=True)
    if failed:
        raise RuntimeError(f"failed measurements {failed}")
    path = cache.result_path(root, "p5_depth28_"+split, cases)
    write(path, dict(split=split, provenance=read(root/"provenance.json"),
                     runs=sorted(rows, key=lambda r: r["tag"])))
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", help="full tag regular expression")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="run only SDE and the numerical oracle")
    ns = ap.parse_args()
    dependencies = [Path(bench.__file__).resolve(), HERE/"economics.py",
                    ROOT/"experiments/calibration/roi.py", ROOT/"tests/framework/oracle.py"]
    root = cache.experiment(ns.out, "depth28", __file__, dependencies, fresh=ns.fresh)
    bundle, source = prepare(root, ns.split)
    print("Verified", root, ns.split, flush=True)
    if not ns.preflight:
        measure(root, ns.split, bundle, source, ns.only, ns.jobs)


if __name__ == "__main__":
    main()
