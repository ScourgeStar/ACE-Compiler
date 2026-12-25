"""Check two 7B M16 Gate kernels from PAIR/{base,single} on dense BF16 data.

Build both fixtures with p8_fixture.build(..., "7b", tensor_n_block=256),
adding tensor_prefer_single_k=True for single. From the repository root run
  source scripts/framework_env.sh
  python3 -B experiments/calibration/p86_gate.py PAIR NEW_OUT --o3 --timeout 1200
Omit --o3 for SDE only. Both SDE checks precede either single-core O3 run.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from roi import counters, measure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/placement"))
import p8_fixture as fx
from ace_compiler.framework import GEM5, digest, read, require, write
from ace_compiler.stage_profile import parse_mlir_access_profiles

M, K, N = 16, 3584, 2368
SE = ROOT / "sim/se_ddr_o3.py"


def inputs(out):
    # Nonzero odd numerators over 16. K*15**2 < 2**24, so all partial
    # sums are exact FP32 multiples of 1/256 in either reduction order.
    rng = np.random.default_rng(86)
    a, w = (2*rng.integers(-8, 8, (rows, K), dtype=np.int32)+1 for rows in (M, N))
    ((a @ w.T).astype("<f4") / 256).tofile(out/"reference")
    with (out/"gate.input").open("xb") as f:
        for v in (a, w.reshape(N//32, 32, K//2, 2).transpose(0, 2, 1, 3)):
            ((v.astype("<f4") / 16).view("<u4") >> 16).astype("<u2").tofile(f)


def prepare(pair, out):
    rows, bundles = {}, []
    for name in ("base", "single"):
        fixture, bundle = fx.load(pair/name, check_sources=True)
        receipt, plan = read(bundle/"receipt.json"), read(bundle/"plan.json")
        build = dict(fx.b.BUNDLES[fx.BUNDLE], tensor_n_block=256)
        if name == "single":
            build["tensor_prefer_single_k"] = True
        require(fixture["profile"] == "7b" and receipt["inputs"]["build"] == build
                and plan["tensor_n_block"] == 256
                and plan.get("tensor_prefer_single_k", False) == (name == "single"), "wrong fixture")
        hashes = receipt["sha256"]
        require(all(digest(bundle/k) == v for k, v in hashes.items()), "changed build artifact")
        ir = "tensor_m16.opt.mlir"
        prof = plan["stage_profile"]
        require(prof["mlir_verified"] and hashes[ir] == prof["mlir_sha256_by_local_m"]["16"],
                "unverified M16 profile")
        p = parse_mlir_access_profiles((bundle/ir).read_text())["gate"]
        require((p["func"], p["shape_m"], p["shape_k"], p["shape_n"], p["tile_m_blocks"],
                 p["tile_n_blocks"]) == ("tensor_m16_gate_proj", M, K, N, 1, 2), "wrong Gate tile")
        require(p["flops"] == 2*M*N*K and p["logical_read_bytes"] == 2*(M+N)*K
                and p["logical_write_bytes"] == 4*M*N, "wrong bias-free projection work")
        rows[name] = dict(profile=p, obj_sha256=hashes["tensor_m16.o"], mlir_sha256=hashes[ir],
                          provenance=receipt["inputs"]["provenance"], receipt_sha256=digest(bundle/"receipt.json"))
        bundles.append(bundle)
    base, single = rows.values()
    require(base["provenance"] == single["provenance"] and base["obj_sha256"] != single["obj_sha256"],
            "inconsistent provenance or identical objects")
    a, b = base["profile"], single["profile"]
    require(a["k_splits"] > 1 and a["n_block"] == 256 and a["apack_repacks"] > 1
            and b["k_splits"] == b["apack_repacks"] == 1 and b["k_block"] == K,
            "expected split-K and single-K schedules")
    symbols = ["tensor_m16_"+x+"_proj" for x in ("q", "k", "v", "o", "gate", "up", "down")]
    subprocess.run(["objcopy", *("--redefine-sym="+k+"=single_"+k for k in symbols),
                    bundles[1]/"tensor_m16.o", out/"single.o"], check=True)
    subprocess.run(["gcc", "-O2", "-std=c11", "-static", "-no-pie", "-ffp-contract=off",
                    "-DACE_ADDRESSED_PIM", "-DACE_GEM5_DOORBELL", "-Wall", "-Werror",
                    "-I", ROOT/"include", "-I", bundles[0], HERE/"p86_gate.c",
                    bundles[0]/"tensor_m16.o", out/"single.o", ROOT/"runtime/ace_scheduler.c",
                    ROOT/"runtime/ace_doorbell.c", "-lm", "-o", out/"gate"], check=True)
    return rows


def simulate(out, name, expected, timeout):
    case = out/name
    case.mkdir()
    args = [name[0], "roi", name[0]+".out"]
    with (case/"run.log").open("xb") as log:
        subprocess.run([GEM5, "-d", case, SE, "--scope", "roi", "--cpu", "o3",
                        "--dram", "ddr5_4ch", "--l2-size", "512KiB", "--guest-cwd", out,
                        out/"gate", *args], cwd=out, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)
    require(digest(out/args[-1]) == expected, name+" O3 output mismatch")
    stat = measure(case, 4)
    summary = read(case/"summary.json")
    (begin, start), (finish, end) = summary["events"]
    require(summary["guest_args"] == args and (begin, finish) == ("work_begin", "work_end")
            and stat["matrix_ops"] == M*N*K//512 and stat["ticks"] == end-start,
            "wrong guest, work or ROI")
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
    parser.add_argument("--timeout", type=int, default=1200, help="seconds per O3 arm")
    args = parser.parse_args()
    require(args.timeout > 0, "expected positive O3 timeout")
    out = args.out.resolve()
    out.mkdir(parents=True)
    inputs(out)
    expected = digest(out/"reference")
    rows = prepare(args.pair.resolve(), out)
    result = dict(scope="7B M16 Gate, one FFN8 shard, A packing inside ROI, no bias or PIM",
                  contrast="single-k", input_sha256=digest(out/"gate.input"), output_sha256=expected,
                  guest_sha256=digest(out/"gate"), variants=rows)
    for name, row in rows.items():
        filename = name[0]+".sde"
        subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", out/"gate", name[0], "sde", filename],
                       cwd=out, check=True, timeout=180)
        require(digest(out/filename) == expected, name+" SDE output mismatch")
        row["sde_exact_elements"] = M*N
        print("SDE", name, "verified", M*N, flush=True)
    if args.o3:
        write(out/"sde.json", result)
        for name, row in rows.items():
            row["roi"] = simulate(out, name, expected, args.timeout)
            print("O3", name, row["roi"]["cycles"], "cycles", flush=True)
        old, new = [r["roi"] for r in rows.values()]
        require(old["config"] == new["config"], "different machines")
        result.update(gem5_sha256=digest(GEM5), se_sha256=digest(SE),
                      cycle_reduction_fraction=1-new["cycles"]/old["cycles"])
    write(out/"result.json", result)


if __name__ == "__main__":
    main()
