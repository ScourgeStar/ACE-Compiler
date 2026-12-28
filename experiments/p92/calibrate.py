"""Extract P92 FFN service coefficients from frozen P91 controls only.

No P92 outcomes, deployment thresholds or mixed-policy cases are inputs.
Run with PYTHONPATH=python python3 -B experiments/p92/calibrate.py .../o3_wave
"""
import argparse
import hashlib
import json
from pathlib import Path

from ace_compiler.tensor_link import _elf


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_case(wave, index, name):
    key = f"{index:03d}_{name}"
    rec = json.loads((wave / "results" / (key + ".json")).read_text())
    dirs = [wave / root / key for root in ("runs", "runs_6h")]
    runs = [d for d in dirs if (d/"summary.json").is_file() and
            json.loads((d/"summary.json").read_text())["roi_us"] == rec["roi_us"]]
    if len(runs) != 1:
        raise ValueError("ambiguous raw record " + key)
    guest = runs[0] / "guest.bin"
    lines = [x.split("ACE_TP_JSON ", 1)[1] for x in guest.read_text(errors="replace").splitlines()
             if "ACE_TP_JSON " in x]
    if len(lines) != 1:
        raise ValueError(key)
    g = json.loads(lines[0])
    if (rec["l2_kib"] != 512 or rec["pim_quantum_divisor"] != 8 or
            not abs(rec["ffn_ms"] * 1e3 - g["ffn_us"]) < 0.001 or
            g["p_count"] != 1 or g["d_count"] != 7 or g["pos_offset"] != 448 or
            g["input_kv"] != [1280, 1280] or g["p_threads"] != 8):
        raise ValueError("unexpected calibration inputs " + key)
    return g, sha(guest)


def fit(wave):
    result = dict(version=1, source="p91:6999214:031-042",
                  manifest_sha256=sha(wave/"cases_manifest.json"),
                  family="BF16-3584-18944-28Q-4KV-128-TP4-FFN8-DDR5-4ch-rank-qdiv8-private512",
                  kernels={})
    if result["manifest_sha256"] != "07080e3755113b8af481d4ba8fb633f6868d43ec89034a5ba135e3295463cb33":
        raise ValueError("not the frozen P91 archive")
    for tag, first in (("TF", 31), ("TFP", 37)):
        folder = wave / "bundles" / ("b28l_" + tag)
        profile = json.loads((folder/"plan.json").read_text())["stage_profile"]
        by_m = {}
        for j, m in enumerate((16, 32, 64)):
            i = first + 2*j
            solo, sh = read_case(wave, i, f"C_pre1l_m{m}_{tag}")
            pair, ph = read_case(wave, i+1, f"C_cross1p7d_m{m}_{tag}")
            ctrl = pair["p8_ctrl"]
            if (solo["mode"] != "prefill" or pair["mode"] != "cross" or pair["gate_enabled"] != 1
                    or solo["m"] != m or pair["m"] != m or ctrl["rel"]["final"] != 1):
                raise ValueError("unexpected modes")
            # The driver releases the gate before the last FFN. Reconstruct the FFN
            # interval backwards from the end of ReduceDown (excludes a few reads
            # of the simulator clock). Only the shared part can lose service.
            end = pair["p_layers_us"][0][-1] - pair["reduce_down_us"]
            begin = end - pair["ffn_us"]
            overlap = sum(max(0., min(end, b) - max(begin, a)) for a,b,_ in ctrl["d_layers_us"])
            lost = (pair["ffn_us"] - solo["ffn_us"]) / overlap
            if not 0 < lost < 1:
                raise ValueError("invalid fraction of lost service")
            stage = profile["buckets"][j]["stages"]["ffn"]
            by_m[str(m)] = dict(
                indices=[i, i+1], guest_sha256=[sh, ph],
                text_sha256=_elf(folder/f"tensor_m{m}.o", relocatable=True)[2],
                solo_us=solo["ffn_us"], shared_us=pair["ffn_us"], overlap_us=round(overlap, 6),
                active_decode_us=round(pair["decode_us"] - pair["gate_wait_us"], 6),
                work_per_us=stage["time_work"] / solo["ffn_us"],
                lost_service=lost)
        result["kernels"][tag] = by_m
    # Pool one marginal coefficient across M. Service loss during the shared FFN
    # is charged only while BOTH engines are active (not during waits or tails).
    tf, tfp = (result["kernels"][k] for k in ("TF", "TFP"))
    extra = sum(tfp[m]["active_decode_us"] - tf[m]["active_decode_us"] for m in tf)
    result["pipeline_decode_loss"] = extra / sum(tfp[m]["overlap_us"] for m in tf)
    if not 0 <= result["pipeline_decode_loss"] < 1:
        raise ValueError("data do not support a nonnegative marginal cost")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    print(json.dumps(fit(parser.parse_args().wave), ensure_ascii=False, indent=2, allow_nan=False))
