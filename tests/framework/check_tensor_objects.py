"""Run a nonzero projection check on the retained objects of an existing tensor bundle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from ace_compiler.framework import digest, open_bundle, read, require, write
from ace_compiler.stage_profile import BUCKET_ROWS
from ace_compiler.tensor_link import verify_linked_projections

PROBE = ROOT / "tests/framework/test_tensor_kernels.c"
PROBE_CORUN = ROOT / "tests/framework/test_corun_kernels.c"
SCHEDULER = ROOT / "runtime/ace_scheduler.c"


def check(bundle, out, audit=False):
    cfg, plan, manifest = open_bundle(bundle)
    require("tensor_lowering" in plan, "need an automatic or aligned tensor bundle")
    tp = manifest["tensor_parallel"]
    ftp = manifest.get("ffn_tensor_parallel", tp)
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    exe = out / "projection-sde"
    stdout = out / "probe.log"
    dual = "joint_prefill" in plan
    corun = "corun_prefill" in plan
    probe_src = PROBE_CORUN if corun else PROBE
    folders = (bundle, bundle/"tf") if dual else (bundle, bundle/"corun") if corun else (bundle,)
    objects = [folder / f"tensor_m{m}.o" for folder in folders for m in BUCKET_ROWS]
    if not audit:
        out.mkdir(parents=True, exist_ok=False)
        subprocess.run([
            os.environ.get("ACE_X86_CC", "gcc"), "-O2", "-std=c11", "-Werror", "-Wall", "-ffp-contract=off",
            "-DACE_ADDRESSED_PIM", f"-DTEST_JOINT={int(dual)}",
            "-ffunction-sections", "-Wl,--gc-sections",
            f"-DTEST_D={d}", f"-DTEST_F={f}", f"-DTEST_KV={kv}", f"-DTEST_TP={tp}",
            f"-DTEST_FFN_TP={ftp}", f"-DTEST_BIAS={int(cfg['qkv_bias'])}", "-I", ROOT/"include",
            "-I", bundle, probe_src, SCHEDULER, *objects, "-o", exe], check=True)
        with stdout.open("xb") as log:
            subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", exe], stdout=log, check=True)
    lines = stdout.read_text(encoding="utf-8").splitlines()
    label = ("TF+TFP seven projections and QKV/GateUp" if dual else
             "CORUN4+SOLO8 seven projections and QKV/GateUp" if corun else
             "all seven projections")
    require(lines == [f"D={d} F={f} TP={tp} FFN={ftp} M={m} {label} exact on every shard"
                      for m in BUCKET_ROWS], "incomplete SDE projection check")
    linked = verify_linked_projections(bundle, [bundle / "ace-sde", bundle / "ace-gem5", exe])
    checked = {str(m): m * (d + 2 * kv + tp * d + 2 * f + ftp * d) for m in BUCKET_ROWS}
    result = dict(scope="nonzero BF16 projections with synthetic operands", model=cfg["model_name"],
                  activations="one selected K per row" if d > 256 else "dense",
                  tensor_parallel=tp, ffn_tensor_parallel=ftp, shards_per_m=4 * tp + 3 * ftp,
                  elements_per_m=checked, exact_elements=sum(checked.values()), sde=lines,
                  bundle_sha256=digest(bundle / "manifest.json"), artifacts=plan["tensor_lowering"]["sha256"],
                  probe_source=digest(probe_src), scheduler_source=digest(SCHEDULER),
                  executable_sha256=digest(exe), stdout_sha256=digest(stdout))
    if dual:
        secondary = verify_linked_projections(bundle/"tf", [bundle/"ace-sde", bundle/"ace-gem5", exe],
                                              fused=True, symbol_suffix="_tf")
        base = sum(checked.values())
        fused = {str(m): m * (d + 2 * kv + 2 * f) for m in BUCKET_ROWS}
        per_m = {m: 2*(checked[m]+fused[m]) for m in checked}
        result.update(activations="base: one K per row, siblings: first, two middle and last K",
                      kernels=["TF", "TFP"], shards_per_m=2*(5*tp + 4*ftp),
                      independent_elements_per_kernel=base, fused_elements_per_kernel=sum(fused.values()),
                      elements_per_m=per_m, exact_elements=sum(per_m.values()),
                      tf_artifacts=plan["joint_prefill"]["tf_plan"]["tensor_lowering"]["sha256"],
                      tf_linked=secondary)
    if corun:
        secondary = verify_linked_projections(bundle/"corun", [bundle/"ace-sde", bundle/"ace-gem5", exe],
                                              fused=True, symbol_suffix="_corun")
        checked_c4 = {str(m): m * (d + 2 * kv + tp * d + 2 * f + 4 * d) for m in BUCKET_ROWS}
        fused = {str(m): m * (d + 2 * kv + 2 * f) for m in BUCKET_ROWS}
        per_m = {m: checked[m] + checked_c4[m] + 2 * fused[m] for m in checked}
        result.update(activations="base: one K per row, siblings: first, two middle and last K",
                      kernels=["CORUN4", "SOLO8"], shards_per_m=(5*tp + 4*ftp) + (5*tp + 4*4),
                      independent_elements_solo8=sum(checked.values()),
                      independent_elements_corun4=sum(checked_c4.values()),
                      fused_elements_per_kernel=sum(fused.values()),
                      elements_per_m=per_m, exact_elements=sum(per_m.values()),
                      corun_artifacts=plan["corun_prefill"]["corun_plan"]["tensor_lowering"]["sha256"],
                      corun_linked=secondary)
    if audit:
        require(result == read(out / "receipt.json"), "projection receipt changed")
    else:
        write(out / "receipt.json", result)
    return dict(result, linked=linked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory, or an earlier check with --audit")
    parser.add_argument("--audit", action="store_true", help="check the saved receipt without launching SDE")
    args = parser.parse_args()
    print(json.dumps(check(args.bundle.resolve(), args.out.resolve(), args.audit), indent=2))
