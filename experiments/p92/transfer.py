"""Freeze the P92 transfer and execute its two decisions. Never replaces an existing run."""
import argparse
import os
from pathlib import Path
import subprocess

from ace_compiler.framework import GEM5, ROOT, SE, WIDE_DOORBELL, digest, open_bundle, read, require, write
from ace_compiler.joint import POLICIES, linked_pair, probe
from ace_compiler.prefill import execution_grid
from ace_compiler.stage_profile import BUCKET_ROWS, parse_mlir_access_profiles
from ace_compiler.tensor_audit import predict_instructions, verify_tensor

HERE = Path(__file__).resolve().parent
MEM = 32 << 30
WIN = 14 << 30
POLICY = ("joint", "sequential")
MAPPING = ["--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
           "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
           "--pim-window-bytes", str(WIN), "--mem-size", "32GiB", "--num-cores", "9",
           "--private-l2", "--max-ticks", "4000000000000", "--pim-detail",
           "--pim-quantum-divisor", "8", "--pim-cacheable-io", "--pim-window-base", str(MEM-WIN)]
WINDOW = dict(rows=13, pos=64, p_layers=4, d_layers=28, batch=2, kv_sum=2562, budget_us=0)
BUDGET = dict(WINDOW, budget_us=50000)
OUTPUT = "1a56df4da56b7c32e4628450a8f852eef6f95dd1e4dfdcf5082c3419fbe28fb2"


def arguments(policy):
    return [f"joint{POLICIES[policy]:02d}", "13", "2", "1536", "64", "8", "1", "fused",
            "1", str(WIN), "0", "24", "4", "28", "1024,1536"]


def compile_driver(b, guest):
    modules = ("addressed_pim", "transformer_layer", "scheduler", "decode_progress",
               "nn_ops", "kv_pool", "doorbell", "tensor")
    flags = ["-O2", "-std=c11", "-pthread", "-static", "-ffp-contract=off",
             "-DACE_ADDRESSED_PIM", "-DACE_INFERENCE_ROPE_RNE",
             "-DACE_ASYNC_RING=1", "-DACE_ENABLE_AVX10_OPS=1",
             "-DACE_GEM5_DOORBELL", f"-DACE_DOORBELL_VA={WIDE_DOORBELL}ULL",
             "-DACE_TENSOR_PARALLEL=4", "-DACE_FFN_TENSOR_PARALLEL=8",
             "-DACE_HAS_STAGE_PROFILE=1", "-DACE_JOINT_PREFILL=1"]
    inputs = [ROOT/"experiments/placement/qwen7b_tp_driver.c",
              *(ROOT/f"runtime/ace_{m}.c" for m in modules), b/"model.o",
              *(folder/f"tensor_m{m}.o" for folder in (b, b/"tf") for m in BUCKET_ROWS),
              b/"ace_nn_ops_avx10.o"]
    cc = os.environ.get("ACE_X86_CC", "gcc")
    subprocess.run([cc, *flags, "-include", b/"placement.h", "-I", ROOT/"include", "-I", b,
                    *inputs, "-lm", "-o", guest], check=True)
    return dict(cc=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
                flags=flags, guest_sha256=digest(guest), linked=linked_pair(b, [guest]))


def verify_functional(b, nz, results):
    require(linked_pair(b) == linked_pair(nz), "SDE and timing projections differ")
    checks = {}
    for k, path in zip(("tf", "tfp"), results, strict=True):
        audit = verify_tensor(nz, path)["execution"]
        r = read(path)
        require(r["engine"] == "sde" and r["verified"] and r["checks"] == ["sde-cross", "sde-serial"]
                and r["source"] == "synthetic" and r["reference"]["greedy_match"] and
                r["unsplit_reference"]["passed"] and r["output_sha256"] == OUTPUT
                and digest(path.parent/"sde-serial/actual.bin") == OUTPUT
                and r["memory"]["joint_policy"] == k and
                [s["window"]["rows"] for s in r["execution"]["joint"]] == [13, 17, 33],
                "missing matched nonzero functional test")
        checks[k] = dict(audit=audit, reference=r["reference"], unsplit=r["unsplit_reference"],
                         output_sha256=r["output_sha256"], requests_sha256=r["requests_sha256"])
    return checks


def work(cfg, plan, b):
    grid = execution_grid(dict(tensor_parallel=4, ffn_tensor_parallel=8,
                               prefill_threads=8, tail_tiles=True), 13, 4)
    epoch = dict(prefill=1, layer_begin=24, layer_end=28, prefill_dispatch=grid)
    counts = []
    for folder in (b, b/"tf"):
        kernels = {m: parse_mlir_access_profiles((folder/f"tensor_m{m}.opt.mlir").read_text(),
                     require_movement=True, include_fused=True) for m in BUCKET_ROWS}
        counts.append(predict_instructions(cfg, plan, kernels, [epoch], 9))
    require(counts[0] == counts[1], "unmatched ACE work")
    d, kv, f = 3584, 512, 18944
    macs = 28 * (2 * d * (2*d + 2*kv + 3*f) + 2*d*WINDOW["kv_sum"])
    return dict(ace=counts[0], pim_macs=macs, commands=28*(7+2*4*2),
                publications=28*2, kv_visible_bytes=28*2*4*kv)


def freeze(out, b, nz, results):
    cfg, plan, manifest = open_bundle(b)
    require(manifest.get("timing_only") and cfg["num_hidden_layers"] == 28, "need 28L timing bundle")
    functional = verify_functional(b, nz, results)
    scores = {p: probe(b, p, [WINDOW, BUDGET]) for p in POLICY}
    def choice(p, i):
        s = scores[p][i]["selected"]
        return s["kernel"], s["mode"]
    require(choice("joint", 0) != choice("sequential", 0), "same primary actions, stop here")
    require(choice("joint", 1) == choice("sequential", 1), "budget check needs a new protocol")
    require(scores["joint"][0]["options"] == scores["sequential"][0]["options"], "different predictors")
    require(len(" ".join(arguments("joint"))) == len(" ".join(arguments("sequential"))),
            "unmatched argv")
    out.mkdir(parents=True)
    driver = compile_driver(b, out/"qwen7b-tp-gem5")
    record = dict(version=1, source_commit=subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  protocol_sha256=digest(HERE/"PROTOCOL.md"), script_sha256=digest(Path(__file__)),
                  bundle_sha256=digest(b/"manifest.json"), ace_opt_sha256=manifest["ace_opt_sha256"],
                  catalog=plan["joint_prefill"]["sha256"], functional=functional,
                  transfer=WINDOW, protection_check=BUDGET, predictions=scores, driver=driver,
                  expected=work(cfg, plan, b), simulator_sha256=digest(GEM5), se_sha256=digest(SE),
                  mapping=MAPPING, args={p: arguments(p) for p in POLICY})
    write(out/"freeze.json", record)
    print("Frozen", digest(out/"freeze.json"), flush=True)


def execute(out, policy):
    record = read(out/"freeze.json")
    guest = out/"qwen7b-tp-gem5"
    require(record["driver"]["guest_sha256"] == digest(guest) and
            digest(GEM5) == record["simulator_sha256"] and digest(SE) == record["se_sha256"]
            and record["protocol_sha256"] == digest(HERE/"PROTOCOL.md")
            and record["script_sha256"] == digest(Path(__file__)) and
            record["mapping"] == MAPPING and record["args"][policy] == arguments(policy),
            "frozen guest, simulator, protocol or arguments changed")
    folder = out/policy
    folder.mkdir()
    cmd = list(map(str, [GEM5, "-d", folder, SE, *MAPPING, guest, *arguments(policy)]))
    write(folder/"launch.json", dict(freeze_sha256=digest(out/"freeze.json"), command=cmd,
                                     job=os.environ.get("SLURM_JOB_ID")))
    with (folder/"run.log").open("x") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(policy, read(folder/"summary.json")["roi_us"], "us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("freeze")
    for key in ("out", "bundle", "nonzero", "tf_result", "tfp_result"):
        prep.add_argument(key, type=Path)
    case = sub.add_parser("run")
    case.add_argument("out", type=Path)
    case.add_argument("policy", choices=POLICY)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.out.resolve(), a.bundle.resolve(), a.nonzero.resolve(), [a.tf_result, a.tfp_result])
    else:
        execute(a.out.resolve(), a.policy)
