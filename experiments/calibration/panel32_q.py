"""Compare two M16 Q code generation plans on a common input and binary.

Use matching 7B P8 fixtures built by p8_fixture.build with n_block=256.
Default is SDE only. With --o3 run two single-core ROIs, no PIM work.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from roi import measure, counters

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/placement"))
import p8_fixture as fx
from ace_compiler.framework import GEM5, digest, read, write, require
from ace_compiler.stage_profile import parse_mlir_access_profiles

M, K, N = 16, 3584, 896
SE = ROOT / "sim/se_ddr_o3.py"


def inputs(out):
    # Dyadic input, weights and bias. All partial sums are exact in FP32.
    r = np.arange(K)
    a = (((np.arange(M)[:, None]*7+r*3) % 13-6)/16).astype("<f4")
    w = (((np.arange(N)[:, None]*5+r*11) % 17-8)/16).astype("<f4")
    b = ((np.arange(N) % 19-9)/8).astype("<f4")
    (a @ w.T + b).tofile(out/"reference")
    with (out/"q.input").open("xb") as f:
        for v in (a, w.reshape(N//32, 32, K//2, 2).transpose(0, 2, 1, 3)):
            (v.view("<u4") >> 16).astype("<u2").tofile(f)
        b.tofile(f)


def prepare(pair, out, single_k):
    bundles, shapes, receipts = [], [], []
    second = ("single", 2) if single_k else ("grouped", 8)
    for name, width in (("base", 2), second):
        f, bundle = fx.load(pair/name, check_sources=True)
        plan, receipt = read(bundle/"plan.json"), read(bundle/"receipt.json")
        require(f["profile"] == "7b" and plan["tensor_n_block"] == 256, "wrong fixture")
        require(all(digest(bundle/k) == v for k, v in receipt["sha256"].items()), "changed file")
        p = parse_mlir_access_profiles((bundle/"tensor_m16.opt.mlir").read_text())["q"]
        require((p["shape_m"], p["shape_k"], p["shape_n"], p["tile_m_blocks"],
                 p["tile_n_blocks"]) == (M, K, N, 1, width), "wrong register tile")
        bundles.append(bundle)
        shapes.append(p)
        receipts.append(receipt)
    require(receipts[0]["inputs"]["provenance"] == receipts[1]["inputs"]["provenance"],
            "different build inputs")
    before, after = shapes
    require(before["flops"] == after["flops"], "different work")
    if single_k:
        require(before["k_splits"] > 1 and after["k_splits"] == 1
                and after["apack_repacks"] == 1, "expected single K reduction")
    else:
        for key in ("k_block", "n_block", "k_splits", "n_blocks"):
            require(before[key] == after[key], "different "+key)
    obj = "tensor_m16.o"
    # Rename only generated functions. Scheduler callbacks stay shared.
    names = ["tensor_m16_"+x+"_proj" for x in ("q", "k", "v", "o", "gate", "up", "down")]
    subprocess.run(["objcopy", *("--redefine-sym="+k+"=wide_"+k for k in names),
                    bundles[1]/obj, out/"wide.o"], check=True)
    for kind, flags in (("sde", []), ("o3", ["-static", "-DACE_GEM5_DOORBELL"])):
        subprocess.run(["gcc", "-O2", "-std=c11", "-DACE_ADDRESSED_PIM", "-ffp-contract=off",
                        "-Werror", "-Wall", *flags, "-I", ROOT/"include", "-I", bundles[0],
                        HERE/"panel32_q.c", bundles[0]/obj, out/"wide.o",
                        ROOT/"runtime/ace_scheduler.c", ROOT/"runtime/ace_doorbell.c",
                        "-lm", "-o", out/kind], check=True)
    return {k: dict(profile=p, obj_sha256=digest(bundle/obj)) for k, p, bundle in
            zip(("n", "w"), shapes, bundles, strict=True)}


def simulate(out, name, expected):
    case = out/name
    case.mkdir()
    with (case/"run.log").open("xb") as log:
        subprocess.run([GEM5, "-d", case, SE, "--scope", "roi", "--cpu", "o3",
                        "--dram", "ddr5_4ch", "--l2-size", "512KiB", "--guest-cwd", out,
                        out/"o3", name, name+".out"], cwd=out, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
    require(digest(out/(name+".out")) == expected, "O3 output mismatch")
    stat = measure(case, 4)
    (_, start), (_, end) = read(case/"summary.json")["events"]
    require(stat["matrix_ops"] == M*N*K//512 and stat["ticks"] == end-start,
            "wrong work or ROI")
    raw = counters(case/"stats.txt")
    stat["l2_misses"] = raw["board.cache_hierarchy.l2cache.overallMisses::total"]
    stat["committed_reads"] = raw["board.processor.cores.core.commitStats0.committedInstType::MemRead"]
    stat["dram_bytes"] = sum(t["dram_read_B"]+t["dram_write_B"] for t in stat["traffic"])
    return stat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--o3", action="store_true")
    parser.add_argument("--single-k", action="store_true",
                        help="compare base/ against single/ instead of grouped/")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    inputs(out)
    expected = digest(out/"reference")
    rows = prepare(args.pair.resolve(), out, args.single_k)
    result = dict(scope="7B M16 Q, one TP4 shard, one O3 core, bias and A packing inside ROI, no PIM",
                  contrast="single-k" if args.single_k else "group-panels",
                  input_sha256=digest(out/"q.input"), output_sha256=expected, variants=rows)
    for name, row in rows.items():
        subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", out/"sde", name, name+".sde"],
                       cwd=out, check=True)
        require(digest(out/(name+".sde")) == expected, "SDE output mismatch")
        row["sde_exact_elements"] = M*N
        print("SDE", name, "verified", M*N, flush=True)
    if args.o3:
        for name, row in rows.items():
            row["roi"] = simulate(out, name, expected)
            print("O3", name, row["roi"]["cycles"], "cycles", flush=True)
        old, new = [r["roi"] for r in rows.values()]
        require(old["config"] == new["config"], "different machines")
        result.update(gem5_sha256=digest(GEM5), se_sha256=digest(SE), guest_sha256=digest(out/"o3"),
                      cycle_reduction_fraction=1-new["cycles"]/old["cycles"])
    write(out/"result.json", result)


if __name__ == "__main__":
    main()
