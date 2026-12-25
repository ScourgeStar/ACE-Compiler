"""Retrospective comparison on Carbon's two known M64 plans. Never used to fit."""
import argparse
from pathlib import Path

from p86_transfer import profiles
from p83_independent import public_grid, choose, predict
from p8_fixture import load
from p82_episode_replay import CompilerDescriptorCalib, profile_from_compiler_descriptors
from ace_compiler.framework import digest, read, require, write


def compare(root, aware, prefill, pair):
    report = read(aware)
    isolated = read(prefill)
    builds = read(pair)["plans"]
    require(report["body_budget_ms"] == 106, "expected moderate 106 ms body window")
    spec = dict(valid=64, pos=448, input_kv=[1280,1280], batch=2, p_layers=4, d_layers=28)
    grid = public_grid(load(root/"base")[0]["cfg"])
    grid_cal = CompilerDescriptorCalib(ffn_bw_bytes_per_us=34716.4320269362)
    rows = {}
    for key, old, new in profiles(root):
        if key == "single":
            continue
        name = {"base":"C", "n0":"B"}[key]
        archived = builds[name]
        _, bundle = load(root/key)
        require(old["profile_sha256"] == archived["profile_sha256"] and
                all(digest(bundle/f"tensor_m{m}.{ext}") == archived["artifacts"][f"tensor_m{m}.{ext}"]
                    for m in (16,32,64) for ext in ("o","opt.mlir")), "different archived kernels")
        tag = name + ("_nblock0" if name == "B" else "_nblock256") + "_prefill_4L"
        record = report["observations"][name]
        row = dict(source_profile=old["profile_sha256"], measured_window_ms=record["body_ms"],
                   measured_decode_ms=record["decode_ms"], gate_wait_ms=record["gate_wait_ms"],
                   measured_prefill_ms=record["prefill_ms"],
                   measured_prefill_roi_ms=isolated[tag]["roi_ms"], observed_K4=record["body_ms"]<=106)
        for method,plan,cal in (("v2",old,None),("movement",new,None),("r_grid",grid,grid_cal)):
            times = predict(plan,cal,64,448,(1280,1280))
            desc = profile_from_compiler_descriptors(plan,spec,cal)
            row[method] = dict(predicted_prefill_ms=desc.prefill_layer_us*4/1000,
                               predicted_window_ms=times[4][0]/1000,
                               predicted_K4=times[4][0]<=106000, choice=choose(times,106))
        rows[name] = row
    return dict(scope="Known P84 development cases, M64, moderate aware 4P28D, not service SLOs.",
                hashes=[digest(aware),digest(prefill),digest(pair)],rows=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","aware","prefill","pair","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    require(not a.out.exists(),"use a fresh output")
    write(a.out,compare(a.root.resolve(),a.aware,a.prefill,a.pair))
