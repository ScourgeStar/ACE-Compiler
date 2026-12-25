"""Prepare P8.3 B/C fixtures and verify their actual object files in SDE.

No simulator is launched. Use a new directory for each build. These are
zero-projection timing guests; the separate SDE probe uses nonzero inputs.
"""
import argparse
import os
from pathlib import Path
import subprocess

import p8_fixture as fx
from ace_compiler.framework import ROOT, digest, read, require, write
from ace_compiler.stage_profile import parse_mlir_access_profiles

PROBE = ROOT / "tests/framework/test_tensor_kernels.c"
ROWS = (16, 32, 64)


def verify(out, n_block):
    f, bundle = fx.load(out, check_sources=True)
    receipt = read(bundle/"receipt.json")
    require(receipt["inputs"]["build"]["tensor_n_block"] == n_block, "wrong build key")
    require(all(digest(bundle/k) == v for k, v in receipt["sha256"].items()), "changed object")
    plan = read(bundle/"plan.json")
    prof = plan["stage_profile"]
    require(prof["mlir_verified"] and plan["tensor_n_block"] == n_block, "invalid profile")
    active = {}
    for m in ROWS:
        ir = bundle/f"tensor_m{m}.opt.mlir"
        require(digest(ir) == prof["mlir_sha256_by_local_m"][str(m)], "MLIR digest mismatch")
        kernels = parse_mlir_access_profiles(ir.read_text())
        require(set(kernels) == {"q","k","v","o","gate","up","down"}, "incomplete variant")
        active[m] = {}
        for name, p in kernels.items():
            if p["use_n_block"]:
                require(p["n_block"] == n_block and p["n_blocks"] > 1, "wrong active N block")
                active[m][name] = p["n_blocks"]
    require(not n_block or set(active[64]) >= {"gate","up","down"}, "missing FFN blocking")
    require(not n_block or "q" in active[32], "missing local-M32 Q blocking")
    cfg = f["cfg"]
    exe = out/"projection-sde"
    subprocess.run(["gcc", "-O2", "-std=c11", "-Werror", "-Wall", "-ffp-contract=off",
                    "-DACE_ADDRESSED_PIM", "-ffunction-sections", "-Wl,--gc-sections",
                    f"-DTEST_D={cfg['hidden_size']}", f"-DTEST_F={cfg['intermediate_size']}",
                    f"-DTEST_KV={cfg['num_key_value_heads']*cfg['head_dim']}",
                    "-DTEST_TP=4", "-DTEST_FFN_TP=8", "-DTEST_BIAS=1",
                    "-I", ROOT/"include", "-I", bundle, PROBE, ROOT/"runtime/ace_scheduler.c",
                    *(bundle/f"tensor_m{m}.o" for m in ROWS), "-o", exe], check=True)
    log = subprocess.check_output([os.environ["ACE_SDE"], "-future-ag", "--", exe], text=True)
    require(all(f"M={m} all seven projections exact" in log for m in ROWS), "incomplete SDE run")
    return dict(n_block=n_block, active_local_m=active, sde=log.splitlines(),
                timing_guest=digest(bundle/fx.ELF), profile_sha256=prof["profile_sha256"],
                fixture=digest(out/"fixture.json"), artifacts=receipt["sha256"],
                mlir=prof["mlir_sha256_by_local_m"], provenance=receipt["inputs"]["provenance"],
                probe_sha256=digest(exe))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.verify_only:
        out.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name, nb in (("B",0), ("C",256)):
        if not args.verify_only:
            fx.build(out/name, "7b", tensor_n_block=nb)
        reports[name] = verify(out/name, nb)
        print(name, reports[name]["sde"], flush=True)
    a, b = reports.values()
    require(a["provenance"] == b["provenance"], "different sources/toolchain")
    require(a["timing_guest"] != b["timing_guest"], "identical guests")
    if not args.verify_only:
        write(out/"pair.json", dict(scope="paired build and SDE only", plans=reports,
                                    probe_source=digest(PROBE), builder=digest(Path(__file__))))
    else:
        old = read(out/"pair.json")
        require(old["probe_source"] == digest(PROBE) and old["builder"] == digest(Path(__file__)),
                "changed probe or pair builder")
        for name, r in reports.items():
            for key in ("timing_guest","profile_sha256","fixture","artifacts","mlir","provenance"):
                require(old["plans"][name][key] == r[key], "changed "+key)


if __name__ == "__main__":
    main()
