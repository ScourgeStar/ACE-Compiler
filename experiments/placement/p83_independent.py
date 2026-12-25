"""Independent P8.3 checks. Only the original A/B receipts are timing observations.

No simulation, stage-C reads, regenerated planner outputs as labels, or post-hoc
choice of budgets. The public-grid baseline observes runtime tensor geometry,
not MLIR, compiler block sizes, a target-M measurement or a compiler prediction.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "python"), str(HERE)]
import p82_episode_replay as ep
import p8_stage_model as sm
from ace_compiler.stage_profile import build_compiled_stage_profile, emit_stage_profile_header

MIB = 1 << 20
MS = (16, 32, 64)
KS = (2, 4, 8)
POS = (64, 256, 448, 704, 960, 1536)
LANES = ((1246,), (1280, 1280), (4032, 4032))
LIMITS = (90, 95, 100, 106, 112, 118, 136)
AB = ("p81_7b_stage_a_v2.json", "p81_7b_stage_b_cand.json")
INPUT_HASHES = ("a3ce0d32722336b8330e8324486307e93d304f6609da4411c65c9ef4d3664a90",
                "40dff4b0d7769227d56cfdcba80e0155c97dd00e9f2acf527da86bc976542cfc")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def public_grid(cfg, *, tp=4, ftp=8, threads=8, freeze_groups=False):
    """Count compulsory logical transfers under the public tensor ABI.

    No cache fit/spill heuristic. Q/K emit FP32, V BF16. O/down use FP32
    partials. Use the same non-GEMM and reduction conventions as the shared
    estimator, so the varying information is limited to GEMM access costs.
    freeze_groups is a negative control, not a recommended policy.
    """
    d, f = cfg["hidden_size"], cfg["intermediate_size"]
    h, hk, dh = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    v = hk * dh
    if not (threads == 8 and tp == 4 and ftp in (4, 8) and d == h * dh
            and hk % tp == 0 and f % (32 * ftp) == 0):
        raise ValueError("This control is scoped to the P8.3 TP4 runtime")
    buckets = []
    for m in MS:
        # Same clipping as run_prefill_layer_mt, before the choice of K.
        cap = 4 if freeze_groups else m // 16
        a, b = min(threads // tp, cap), min(threads // ftp, cap)
        bias = a * (d + 2*v) * 4 if cfg["qkv_bias"] else 0

        def stage(rd, wr):
            return {"dram_read_bytes": rd, "dram_write_bytes": wr}

        stages = {
            "qkv": stage(a*2*d*(d+2*v) + 6*m*d*tp + bias, m*(4*d+6*v)),
            "attn_kv": stage(m*(2*d+4*v), m*(6*d+2*v)),
            "o_proj": stage(a*2*d*d + 2*m*d + 4*m*d*(tp+1), 4*m*d*tp + 6*m*d),
            "ffn": stage(b*6*d*f + 4*m*d*ftp + 2*m*f + 4*m*d*(ftp+1),
                         8*m*f + 4*m*d*ftp + 4*m*d),
        }
        buckets.append(dict(padded_m=m, tp_attn=tp, tp_ffn=ftp, attn_groups=a,
                            ffn_groups=b, stages=stages))
    return dict(hidden_size=d, intermediate_size=f, head_dim=dh, num_q_heads=h,
                num_kv_heads=hk, buckets=buckets, source="runtime_abi_logical_volume",
                decode=dict(weight_bytes_per_layer=2*d*(2*d+2*v+3*f),
                            kv_bytes_per_token_per_layer=4*v,
                            linear_cmds_per_microbatch=7, kv_cmds_per_req=2*hk,
                            decode_micro_batch=0))


def predict(profile, cal, m, pos, lanes):
    spec = dict(valid=m, pos=pos, input_kv=list(lanes), batch=len(lanes), d_layers=28)
    mode = "dynamic_v2" if pos >= 128 else "basic"
    hw = sm.ModelHardwareParams()
    result = {}
    for k in KS:
        desc = ep.profile_from_compiler_descriptors(profile, dict(spec, p_layers=k), cal)
        sim = sm.simulate_epoch(desc, mode, hw)
        result[k] = (sim["roi_us"], sim["decode_us"])
    return result


def choose(pred, limit_ms):
    """Independently score a zero-age state with 8 P layers remaining."""
    lim = limit_ms * 1000
    def key(k):
        roi, dec = pred[k]
        gap = max(0., roi - lim)
        late = max(0., (8 // k) * roi - 320000)
        return (gap > 0, gap == 0 and late > 0,
                roi/k + 0.22*dec + 5*gap + 2*late, k)
    return min(KS, key=key)


C_CHECK = r"""
#include <stdio.h>
#include "stage_profile.h"
int main(void) {
    unsigned m,pos,b,kv,limit;
    ace_hw_stage_calib_t hw=ace_default_hw_stage_calib();
    while(scanf("%u%u%u%u%u", &m,&pos,&b,&kv,&limit)==5) {
        ace_joint_action_t a=ace_profile_select_k_fixed_gate(
            &ace_compiled_stage_profile,&hw,m,pos,8,28,b,kv,0.,0.,limit*1000.,320000.,0);
        printf("%u %u",a.k_slice_layers,a.use_phase_aware);
        for (unsigned k=2;k<=8;k*=2) {
            ace_joint_epoch_pred_t p=ace_profile_predict_joint_epoch_us(
                &ace_compiled_stage_profile,&hw,m,pos,k,28,b,kv,pos>=128,0);
            printf(" %.12f %.12f",p.roi_us,p.decode_cont_us);
        }
        puts("");
    }
    return 0;
}
"""


def c_check(plan, cases, compiler_predictions):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td)
        (path / "stage_profile.h").write_text(emit_stage_profile_header(plan))
        (path / "probe.c").write_text(C_CHECK)
        subprocess.run(["gcc", "-std=c11", "-O2", "-I", str(ROOT / "include"),
                        str(path / "probe.c"), "-o", str(path / "probe"), "-lm"], check=True)
        raw = "".join(f"{m} {pos} {len(lanes)} {sum(lanes)+len(lanes)} {limit}\n"
                      for m, pos, lanes, limit in cases)
        lines = subprocess.check_output([str(path / "probe")], input=raw, text=True).splitlines()
    if len(lines) != len(cases):
        raise ValueError("incomplete C results")
    errors, mismatches = [], []
    for (m, pos, lanes, limit), line in zip(cases, lines):
        ks, gate, *times = line.split()
        preds = compiler_predictions[m, pos, lanes]
        errors.extend(abs(float(x)-y) for x, y in zip(times, [v for k in KS for v in preds[k]]))
        if int(ks) != choose(preds, limit) or int(gate) != int(pos >= 128):
            mismatches.append([m, pos, lanes, limit, int(ks), choose(preds, limit), int(gate)])
    return dict(interface="ace_profile_select_k_fixed_gate", states=len(lines),
                max_abs_error_us=max(errors), mismatches=mismatches)


def compare_plan(name, plan, runtime, frozen, cal_p, cal_r):
    preds, disagreements = {}, []
    counts = {m: dict(states=0, public_grid_vs_P=0, frozen_groups_vs_P=0) for m in MS}
    cases = list(product(MS, POS, LANES, LIMITS))
    for m, pos, lanes in product(MS, POS, LANES):
        p = predict(plan, cal_p, m, pos, lanes)
        r = predict(runtime, cal_r, m, pos, lanes)
        flat = predict(frozen, cal_r, m, pos, lanes)
        preds[m, pos, lanes] = p
        for limit in LIMITS:
            kp, kr, kf = [choose(x, limit) for x in (p, r, flat)]
            counts[m]["states"] += 1
            counts[m]["public_grid_vs_P"] += int(kp != kr)
            counts[m]["frozen_groups_vs_P"] += int(kp != kf)
            if kp != kr:
                disagreements.append(dict(m=m, pos=pos, lanes=lanes, budget_ms=limit,
                    k_P=kp, k_grid=kr, modeled_ms_P=[round(p[k][0]/1000, 6) for k in KS],
                    modeled_ms_grid=[round(r[k][0]/1000, 6) for k in KS]))
    b = plan["buckets"][-1]
    st = b["stages"]
    vol = lambda key: sum(s[key+"_read_bytes"] + s[key+"_write_bytes"] for s in st.values()) / MIB
    return dict(plan=name, profile_sha256=plan["profile_sha256"], mlir=plan["mlir_sha256_by_local_m"],
                m64_logical_mib=vol("logical"), m64_estimated_mib=vol("dram"),
                m64_ffn_weight_reads_mib=st["ffn"]["weight_bytes_sharded_reads"]/MIB,
                action_differences=counts, grid_disagreements=disagreements,
                c_vs_python=c_check(plan, cases, preds))

def observed(datasets, plan, runtime, cal_p, cal_r):
    rows = []
    for ds in datasets:
        for sp in ds["specs"]:
            if (sp["p_layers"], sp["d_layers"]) != (4, 28):
                continue
            r = {v["arm"]: v for v in ds["rows"] if v["case"] == sp["case"]}
            case = sp["case"]
            arm = "aware" if sp["gate"] else "basic"
            m, pos, lanes = sp["valid"], sp["pos"], sp["input_kv"]
            measured = r[arm]["roi_us"] / 1000
            p = predict(plan, cal_p, m, pos, lanes)[4][0]/1000
            g = predict(runtime, cal_r, m, pos, lanes)[4][0]/1000
            original_limits = {"moderate": [103.5, 106], "long": [112, 118]}.get(case, [])
            pre = r["prefill"]
            rd = sum(pre["dram_read_bytes"])/MIB/4
            wr = sum(pre["dram_write_bytes"])/MIB/4
            rows.append(dict(case=case, m=m, arm=arm, measured_window_ms=measured,
                             predicted_P_ms=p, predicted_grid_ms=g,
                             standalone_prefill_host_mib_per_layer=dict(read=rd, write=wr, total=rd+wr),
                             window_only=[dict(budget_ms=t, P_pass=p<=t, grid_pass=g<=t,
                                               measured_pass=measured<=t) for t in original_limits]))
    return rows


def history(path):
    data = {x["tag"]: x for x in json.loads(path.read_text())}
    result = {}
    for m in MS:
        def standalone(arch):
            e = data[f"pre_{arch}_m{m}_pos0"]
            return dict(time_2L_ms=e["roi_2l_us"]/1000,
                        host_mib_per_layer=(e["dram_rd_mib"]+e["dram_wr_mib"])/2)
        result[f"m{m}"] = [standalone(a) for a in ("2x4","hyb8p")]
    for db in (1, 4):
        def pair(arch):
            s, p = [data[f"pair_{arch}_db{db}_{mode}"] for mode in ("serial","cross")]
            return dict(serial_ms=s["roi_2l_us"]/1000, cross_ms=p["roi_2l_us"]/1000,
                        overlap_saving_ms=(s["roi_2l_us"]-p["roi_2l_us"])/1000,
                        cross_row_conf=p["row_conf"])
        old, new = pair("2x4"), pair("hyb8p")
        result[f"db{db}"] = dict(ffn4=old, ffn8=new,
            delta_overlap_saving_ms=new["overlap_saving_ms"]-old["overlap_saving_ms"])
    return result


def sensitivity(plan_c):
    """B->C: additional logical A reads vs conditional C reload/store volume."""
    a, partial, w = 0, 0, 0
    for stage in plan_c["buckets"][2]["stages"].values():
        for proj, z in stage.get("projections", {}).items():
            m, n, k = (z["shape_"+d] for d in ("m","n","k"))
            a += stage["workers"] * (z["n_blocks"]-1) * 2*m*k
            if proj in ("gate","up","down"):
                partial += stage["workers"] * (z["k_splits"]-1) * 8*m*n
            if proj == "down":
                w = 2*z["n_block"]*z["k_block"]
    return dict(extra_logical_A_mib=a/MIB, ffn_intermediate_C_mib=partial/MIB,
                fraction_if_all_partial_C_saved=partial/a,
                down_streamed_weight_per_full_N_K_block_kib=w/1024)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipts", type=Path, default=HERE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    paths = [args.receipts / f for f in AB]
    if tuple(map(digest, paths)) != INPUT_HASHES:
        raise ValueError("expected the original P8.1 v2 A and B files")
    datasets = [json.loads(p.read_text()) for p in paths]
    cfg = json.loads((ROOT / "models/qwen2.5-7b.json").read_text())
    history_file = HERE/"p6_7b_p0_8p_reuse.json"
    # Baseline fits its OWN rates on exactly the two M64 2P2D observations.
    rg = public_grid(cfg)
    cal_r = ep.calibrate_compiler_descriptors_2p2d(paths[0], rg)
    plans = {}
    for name, ftp, nb in (("A",4,0), ("B",8,0), ("C",8,256)):
        variants = ep.load_or_compile_mlir_variants(cfg, tp=4, ffn_tp=ftp, n_block=nb)
        if not variants or set(variants) != set(MS):
            raise RuntimeError("real ace-opt and all three tensor variants required")
        plans[name] = build_compiled_stage_profile(cfg, tp=4, ffn_tp=ftp, prefill_threads=8,
                                                   mlir_variants=variants)
    cp = plans["C"]
    cal_p = ep.calibrate_compiler_descriptors_2p2d(paths[0], cp)
    out = dict(
        scope="Model disagreement only. P8.1 has M64 K4 body receipts, no K2/K8 outcome labels. "
              "P6 is a separate older build. No service TTFT, ITL or measured A/B/C gain inferred.",
        hashes={p.name:digest(p) for p in paths+[history_file, ROOT/"build/ace-framework/tools/ace-opt/ace-opt"]},
        inputs=dict(rows=MS,positions=POS,lanes=LANES,limits_ms=LIMITS,k=KS,rem_p=8,
                    decode_layers=28,fragment_budget_ms=320,calibration=["moderate_2p2d","long_2p2d"]),
        fit=dict(P=asdict(cal_p),grid=asdict(cal_r)), plans={},
        historical_p6_ffn4_then_ffn8=history(history_file),
        p81_observed=observed(datasets,cp,rg,cal_p,cal_r),
        B_to_C_conditional=sensitivity(cp))
    for name, plan in plans.items():
        ftp = 4 if name == "A" else 8
        out["plans"][name] = compare_plan(
            name, plan, public_grid(cfg,ftp=ftp), public_grid(cfg,ftp=ftp,freeze_groups=True),
            cal_p, cal_r)
        print(name, out["plans"][name]["action_differences"])
        c = out["plans"][name]["c_vs_python"]
        print("C parity: mismatches, max abs error (us)", len(c["mismatches"]), c["max_abs_error_us"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if any(r["c_vs_python"]["mismatches"] or r["c_vs_python"]["max_abs_error_us"] > 0.001
           for r in out["plans"].values()):
        raise SystemExit("fixed gate C/Python mismatch, see JSON")


if __name__ == "__main__":
    main()
