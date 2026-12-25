"""Prediction path never opens ROI outputs. Compare later with verified measurements."""
import argparse
from pathlib import Path
import p8_fixture as fx
import p82_episode_replay as ep
from p86_m16 import SPEC, PLANS, collect
from ace_compiler.framework import digest, read, write, require
from ace_compiler.movement import ANCHOR, loop_work, movement_profile
from ace_compiler.stage_profile import build_compiled_stage_profile, projection_movement


def profiles(root):
    for name in PLANS:
        f, b = fx.load(root/name)
        old = read(b/"plan.json")["stage_profile"]
        ir = {}
        for m in (16,32,64):
            p = b/f"tensor_m{m}.opt.mlir"
            require(digest(p) == old["mlir_sha256_by_local_m"][str(m)], "IR differs from linked plan")
            ir[m] = p.read_text()
        opts = dict(tp=4, ffn_tp=8, prefill_threads=8, mlir_variants=ir)
        require(build_compiled_stage_profile(f["cfg"], **opts) == old, "changed v2 plan")
        p = build_compiled_stage_profile(f["cfg"], **opts, include_movement=True)
        if name == "base":
            for k,s in p["buckets"][2]["stages"].items():
                require((s["dram_read_bytes"]+s["dram_write_bytes"],
                         loop_work(s["logical_read_bytes"] + s["logical_write_bytes"],s["movement"]))
                        == ANCHOR[k], "M64 normalization anchor mismatch: "+k)
        yield name, old, movement_profile(p)


def predict(root):
    plans = {}
    for name, old, new in profiles(root):
        stages = new["buckets"][0]["stages"]
        gate = stages["ffn"]["projections"]["gate"]
        short = dict(SPEC, d_layers=0, batch=0, input_kv=[])

        def timing(profile):
            d = ep.profile_from_compiler_descriptors(profile, short)
            return dict(prefill_us=d.prefill_layer_us, ffn_us=d.ffn_us,
                        fused_qkv_attn_o_us=d.qkv_us+d.attn_o_us)

        # Keep byte-for-byte compatibility with the original prediction receipt.
        plans[name] = dict(source_profile=old["profile_sha256"], profile=new["profile_sha256"],
                           movement=timing(new),
                           gate_work=loop_work(gate["logical_read_bytes"]+gate["logical_write_bytes"],
                                               projection_movement(gate)),
                           v2=timing(old))
    return dict(scope="Single-panel M16 Prefill. Work estimates are not DRAM counters.",
                gate_predicted_cycle_reduction=1-plans["single"]["gate_work"]/plans["base"]["gate_work"],
                plans=plans)


def evaluate(root, prediction, gate_report):
    require(prediction == predict(root), "frozen estimates changed")
    obs = collect(root)["plans"]
    estimates = prediction["plans"]
    gate = read(gate_report)
    for k in ("base","single"):
        _, bundle = fx.load(root/k)
        require(gate["variants"][k]["obj_sha256"] == digest(bundle/"tensor_m16.o"),
                "unmatched Gate object")
    work = {}
    for k, _, prof in profiles(root):
        stages = prof["buckets"][0]["stages"]
        work[k] = {name:s["movement"] for name,s in stages.items()}
    residuals = {}
    for method in ("v2","movement"):
        signed = {k:estimates[k][method]["prefill_us"]-row["prefill_us"] for k,row in obs.items()}
        groups = {}
        for k in estimates:
            groups.setdefault(estimates[k][method]["prefill_us"], []).append(k)
        residuals[method] = dict(signed_error_us=signed,
            mae_us=sum(map(abs,signed.values()))/len(signed),
            ranking_with_ties=[groups[x] for x in sorted(groups)])
    return dict(layer=obs,loop_counts=work,errors=residuals,observed_ranking=sorted(obs,key=lambda k:obs[k]["prefill_us"]),
                gate_predicted_cycle_reduction=prediction["gate_predicted_cycle_reduction"],
                gate_cycle_reduction=gate["cycle_reduction_fraction"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--compare",nargs=2,type=Path,metavar=("PREDICTION","GATE"))
    args=ap.parse_args()
    root=args.root.resolve()
    require(not args.out.exists(),"use a new output file")
    write(args.out, evaluate(root,read(args.compare[0]),args.compare[1]) if args.compare else predict(root))
