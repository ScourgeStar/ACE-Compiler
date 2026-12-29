"""Time one preselected W3b window with the P93 physical machine left untouched."""
import argparse
import json
import os
from pathlib import Path
from build import HERE, MACHINE, P93, ROOT, SE, SIM, T02, command, sha, write

LIBXSMM="31a5bfaa335a7a9156077c425d7455048a021887"
TARBALL="2f5ab8da2e14151c3ccf66adcd086f7c845fbb9e95b588fb978a0dce3cc5640a"
AVX="eb99cc8654983ff4a7c52bf33a6040f6799f2b74cc9cc21ae1e58ef09f5c8f3a"

def main(lib):
    out=lib/"xsmm16"
    freeze=P93/"frozen/freeze.json"
    case=MACHINE["cases"][8]
    assert case["name"]=="08_w3b_handover_m32_52500us_joint"
    assert sha(SIM)==MACHINE["simulator_sha256"] and sha(SE)==MACHINE["se_sha256"]
    assert sha(T02/"manifest.json")==MACHINE["bundle_sha256"]
    assert sha(T02/"ace_nn_ops_avx10.o")==AVX
    assert json.loads((T02/"manifest.json").read_bytes())["source"]=="zero-timing"
    assert sha(lib/"libxsmm.tar.gz")==TARBALL
    assert "XSMM_OK rows=16 outputs=905216" in (out/"check-sde.log").read_text()
    assert "XSMM_OK rows=16 outputs=2176" in (out/"compat/guest.bin").read_text()
    test=json.loads((out/"host-sde.log").read_text().split("HOST_JSON ")[1])
    assert test["verified"] and test["checked_outputs"]==121856
    assert test["d_appends"]==2 and test["p_appends"]==32 and test["workers"]==8
    assert test["input_kv"]==[1024,1536] and test["dec_physical_rows"]==16
    src=[HERE/name for name in ("build.py","run.py","xsmm.h","host.c","check.c")]
    src.extend(ROOT/"runtime"/name for name in ("ace_nn_ops.c","ace_kv_pool.c","ace_doorbell.c"))
    src.extend(ROOT/"include/ace/Runtime"/name for name in ("ace_hetero_runtime.h","ace_addressed_pim.h"))
    bins=[out/name for name in ("libkernels.o","exports.json","host-o3","host-sde","check-sde.log",
                                 "host-sde.log","compat/guest.bin")]
    exports=json.loads((out/"exports.json").read_bytes())
    assert len(exports)==8
    for name,meta in exports.items():
        assert sha(out/(name+".bin"))==meta["sha256"]
    args=["host08x",*case["args"][1:]]
    run=out/"w3b"
    run.mkdir(exist_ok=False)
    cmd=list(map(str,[SIM,"-d",run,SE,*MACHINE["mapping"],out/"host-o3",*args]))
    record=dict(freeze_sha256=sha(freeze),case=case,command=cmd,job=os.environ.get("SLURM_JOB_ID"),
                baseline="reconstructed 8-worker LIBXSMM ACE1, D then P, 2 valid / 16 physical D rows",
                simulator_sha256=MACHINE["simulator_sha256"],se_sha256=MACHINE["se_sha256"],
                source_sha256={str(s.relative_to(ROOT)):sha(s) for s in src},
                artifacts_sha256={str(s.relative_to(out)):sha(s) for s in bins},
                libxsmm_commit=LIBXSMM,tar_sha256=TARBALL,vector_ops_sha256=AVX,
                exporter_sha256=sha(lib/"export"),exports=exports)
    write(run/"launch.json",record)
    print("W3b on the frozen P93 mapping. Guest:",sha(out/"host-o3"),flush=True)
    command(cmd,out,run/"run.log")
    print((run/"guest.bin").read_text().strip())
    print("Simulated ROI in microseconds",json.loads((run/"summary.json").read_bytes())["roi_us"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("lib",type=Path)
    main(parser.parse_args().lib.resolve())
