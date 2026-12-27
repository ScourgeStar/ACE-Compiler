"""Build zero-projection P8 guests. No checkpoint reads or simulator launches."""
import argparse
from pathlib import Path
import os
import subprocess

import bench_p6_7b as b
from ace_compiler.auto_plan import AUTO_PLAN_MODES
from ace_compiler.framework import open_bundle, require
import p8_analysis as analysis

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "qwen7b_tp_driver.c"
BUNDLE = "shared_t4_f8"
ELF = "qwen7b-tp-gem5"
MODES = dict(prefill="preonly", decode="deconly", serial="serial0", basic="cross00", aware="cross00")
GIB = 1 << 30


def profile(name):
    require(name in ("tiny", "7b"), "unknown profile")
    if name == "7b":
        return dict(b.QWEN7B_2L_CFG, num_hidden_layers=28, model_name="P8-7B-28L-body"), 32, 16*GIB
    cfg = b.read(HERE / "p6_grid_config.json")
    return dict(cfg, num_hidden_layers=28, max_position_embeddings=4096, model_name="P8-H128-28L"), 4, b.WIN_BYTES


def design(name):
    if name == "7b":
        analysis.checked_predictions()
        return analysis.cases()
    require(name == "tiny", "unknown profile")
    return [dict(stage="smoke", case=tag, valid=n, padded_m=16 if n<=16 else 32 if n<=32 else 64,
                 pos=pos, p_start=start, p_layers=pl, d_layers=dl, groups=1, batch=len(kv),
                 input_kv=kv, gate=pos>=128)
            for tag, n, pos, start, pl, dl, kv in (
                ("boundary", 17, 128, 0, 4, 28, [16, 22]),
                ("off", 17, 64, 0, 4, 28, [16, 22]),
                ("odd", 13, 128, 25, 3, 3, [8, 21, 32]),
                ("full", 64, 128, 24, 4, 28, [22, 22]))]


def guest_args(case, arm, window):
    lanes = case["input_kv"]
    require(case["batch"] == len(lanes) and case["groups"] == 1, "one snapshot required")
    return list(map(str, (MODES[arm], case["valid"], len(lanes), max(lanes), case["pos"], 8, 1,
                          "fused", 1, window, int(arm=="aware"), case["p_start"], case["p_layers"],
                          case["d_layers"], ",".join(map(str, lanes)))))


def _files(exp, name):
    bundle = exp/("bundle_"+BUNDLE)
    files = [exp/"model.json", exp/"provenance.json", bundle/ELF, *(bundle/f for f in
             ("receipt.json", "manifest.json", "config.json", "plan.json", "weights.bin"))]
    if name == "tiny":
        files.append(bundle/"driver-sde")
    if "tensor_lowering_version" in b.read(bundle/"manifest.json"):
        _, plan, _ = open_bundle(bundle)
        artifacts = plan["tensor_lowering"]["sha256"]
        receipt = b.read(bundle/"receipt.json")
        require(all(receipt["sha256"].get(k) == v for k, v in artifacts.items()),
                "P8 driver and tensor compiler receipts disagree")
        files.extend(bundle/k for k in artifacts)
    return files


def build(out, name, *, tensor_n_block=None, tensor_group_panels=False, tensor_prefer_single_k=False,
          tensor_auto_plan=False, tensor_align_apack=False):
    require(not (tensor_auto_plan and (tensor_n_block is not None or tensor_group_panels
                                      or tensor_prefer_single_k)), "choose manual or automatic blocking")
    cfg, mem, window = profile(name)
    specs = design(name)
    out.mkdir(parents=True, exist_ok=False)
    exp = b.cache.experiment(out, "current", __file__, [DRIVER, Path(b.__file__).resolve(),
                             HERE/"p8_predictions.json"])
    config = exp/"model.json"
    b.write(config, cfg)
    b.build_drivers(exp, config, [BUNDLE], tensor_n_block=tensor_n_block,
                    tensor_group_panels=tensor_group_panels, tensor_prefer_single_k=tensor_prefer_single_k,
                    tensor_auto_plan=tensor_auto_plan, tensor_align_apack=tensor_align_apack)
    bundle = exp/("bundle_"+BUNDLE)
    elf = bundle/ELF
    require(b.read(bundle/"manifest.json")["source"] == "zero-timing", "unexpected weights")
    if name == "tiny":
        # Same sources as the O3 guest with a functional PIM backend.
        modules = ("addressed_pim", "transformer_layer", "scheduler", "decode_progress", "nn_ops",
                   "kv_pool", "doorbell", "tensor")
        subprocess.run([os.environ.get("ACE_X86_CC", "gcc"), "-O2", "-std=c11", "-pthread", "-ffp-contract=off",
                        "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE", "-DACE_ASYNC_RING=1",
                        "-DACE_ENABLE_AVX10_OPS=1", "-DACE_TENSOR_PARALLEL=4", "-DACE_FFN_TENSOR_PARALLEL=8",
                        "-include", bundle/"placement.h", "-I", b.ROOT/"include", "-I", bundle, DRIVER,
                        *(b.ROOT/f"runtime/ace_{m}.c" for m in modules), bundle/"model.o",
                        *(bundle/f"tensor_m{m}.o" for m in (16,32,64)), bundle/"ace_nn_ops_avx10.o",
                        "-lm", "-o", bundle/"driver-sde"], check=True)
    files = _files(exp, name)
    b.write(out/"fixture.json", dict(version=1, profile=name, mem_gib=mem, window=window, cfg=cfg,
            cases=specs, exp=exp.name, files={p.relative_to(out).as_posix():b.digest(p) for p in files}))
    print("Built", name, b.digest(elf), flush=True)


def load(out, check_sources=False):
    f = b.read(out/"fixture.json")
    name = f["profile"]
    require(f["version"] == 1 and (f["cfg"],f["mem_gib"],f["window"]) == profile(name)
            and f["cases"] == design(name), "fixture or plan mismatch")
    exp = out/f["exp"]
    require(exp.parent == out and exp.name.startswith("experiment-"), "unexpected fixture location")
    bundle = exp/("bundle_"+BUNDLE)
    prov = b.read(exp/"provenance.json")
    require(exp.name == "experiment-"+b.cache.fingerprint(prov)[:24], "source receipt changed")
    files = _files(exp, name)
    require({p.relative_to(out).as_posix():b.digest(p) for p in files} == f["files"]
            and b.read(exp/"model.json") == f["cfg"], "changed build artifact")
    if check_sources:
        if os.environ.get("ACE_CROSS_HOST_FIXTURE") == "1":
            require(b.digest(b.SE) == prov["tools"]["se"], "changed tool se")
            subprocess.run(["python3", "-B", str(b.ROOT/"scripts/check_gem5_sources.py"),
                            "--gem5", str(b.GEM5.parents[2])], check=True)
        else:
            require(all(b.digest(b.ROOT/k) == v for k,v in prov["files"].items()), "sources changed, rebuild separately")
            for k,path in (("gem5.fast",b.GEM5),("se",b.SE)):
                require(b.digest(path)==prov["tools"][k], f"changed tool {k}")
    return f, bundle


def functional(out):
    f, bundle = load(out, True)
    require(f["profile"] == "tiny", "SDE checks use the H128 fixture")
    sde = [os.environ["ACE_SDE"], "-future-ag", "--", bundle/"driver-sde"]
    for case in f["cases"]:
        for arm in MODES:
            args = guest_args(case, arm, 64<<20)
            result = subprocess.run([*sde,*args], text=True, capture_output=True, timeout=180)
            require(result.returncode == 0, f"{case['case']} {arm} failed: {result.stderr[-800:]}")
            import json
            r = json.loads(result.stdout.split("ACE_TP_JSON ")[1])
            require(r["input_kv"] == case["input_kv"] and r["p_begin"] == case["p_start"]
                    and r["p_count"] == case["p_layers"] and r["d_count"] == case["d_layers"]
                    and r["gate_enabled"] == int(arm=="aware" and case["gate"])
                    and r["commands"] == (0 if arm=="prefill" else case["d_layers"]*(7+8*case["batch"])),
                    "invalid SDE output")
        print("SDE passed", case["case"], flush=True)
    for idx,value in ((-1,"22"), (-1,"0,22"), (-1,"22,23"), (-1,"22,16,22"),
                      (-1,"16,22x"), (-4,"25"), (-3,"0"), (-2,"29"), (9,"4096")):
        args = guest_args(f["cases"][0], "aware", 64<<20)
        args[idx] = value
        r = subprocess.run([*sde,*args], capture_output=True, timeout=60)
        require(r.returncode == 2, f"invalid args accepted or crashed {idx} {value}")
    print("SDE rejected malformed or oversized inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tiny","7b","sde"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--tensor-auto-plan", nargs="?", const="auto", default=False, choices=AUTO_PLAN_MODES)
    parser.add_argument("--tensor-align-apack", action="store_true")
    parser.add_argument("--tensor-n-block", type=int, choices=(0, 256))
    parser.add_argument("--tensor-group-panels", action="store_true")
    parser.add_argument("--tensor-prefer-single-k", action="store_true")
    args = parser.parse_args()
    opts = {key: value for key, value in vars(args).items() if key.startswith("tensor_")}
    if args.action == "sde":
        if any(value is not None and value is not False for value in opts.values()):
            parser.error("sde verifies the existing fixture and takes no build options")
        functional(args.out.resolve())
    else:
        if args.tensor_auto_plan and (args.tensor_n_block is not None or args.tensor_group_panels
                                      or args.tensor_prefer_single_k):
            parser.error("choose manual or automatic blocking")
        build(args.out.resolve(), args.action, **opts)
