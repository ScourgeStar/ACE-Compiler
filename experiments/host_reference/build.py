"""Build LIBXSMM ACE1 projections and the W3b host reference. Nothing is JITed in the ROI."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P93=ROOT/"experiments/p93"
MACHINE=json.loads((P93/"frozen/freeze.json").read_bytes())
SIM=Path(os.environ["ACE_GEM5_ROOT"])/"build/X86/gem5.fast"
SE=ROOT/"sim/se_ace_pim.py"
T02=Path(MACHINE["bundle_path"])
WIDE=str(0x2000000000)+"ULL"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, obj):
    p.write_text(json.dumps(obj,indent=2)+"\n")

def command(argv, cwd, log=None):
    if log is None:
        subprocess.run(argv,cwd=cwd,check=True)
    else:
        with log.open("wb") as f:
            subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)

def gen(out,lib,small):
    out.mkdir(exist_ok=False)
    assembly=[]
    header=[f"#define DEC_N {small}"]
    names=[]
    meta={}
    for m in (small,32):
        for k,n in [(3584,512),(3584,3584),(3584,18944),(18944,3584)]:
            name=f"xsmm_r{m}_k{k}_n{n}"
            params=f"gemm BF16 BF16 F32 F32 64 {m} {k} 64 {m} {n} 1 0 0 0 0 1 1 1 0 nopf nobr 1 0 0 0 0"
            command([lib/"export","ace1",name+".bin",*params.split()],out,out/(name+".log"))
            meta[name]=dict(params=params,sha256=sha(out/(name+".bin")))
            names.append(name)
            header.append(f"extern void {name}(const libxsmm_gemm_param *p);")
            assembly.append(f'.text\n.p2align 6\n.global {name}\n.type {name},@function\n'
                            f'{name}:\n.incbin "{name}.bin"\n.size {name},.-{name}\n')
    expected=json.loads((ROOT/"experiments/calibration/projection/result.json").read_bytes())
    assert meta["xsmm_r32_k3584_n512"]["sha256"]==expected["files"]["tile.bin"]
    header.append("static void (*const lib_fns[])(const libxsmm_gemm_param *)={"+",".join(names)+"};")
    (out/"libkernels.h").write_text("\n".join(header)+"\n")
    (out/"libkernels.S").write_text("\n".join(assembly)+'.section .note.GNU-stack,"",@progbits\n')
    command(["gcc","-c","libkernels.S","-o","libkernels.o"],out)
    write(out/"exports.json",meta)

def build(out,lib,name):
    flags=["-O2","-std=c11","-pthread","-ffp-contract=off","-ffunction-sections",
           "-fdata-sections","-Wl,--gc-sections","-Wall","-Wextra","-DACE_ADDRESSED_PIM",
           "-DACE_ENABLE_AVX10_OPS=1","-DACE_INFERENCE_ROPE_RNE","-I.", "-I",HERE,
           "-I",lib/"libxsmm/include","-I",ROOT/"include","-I",T02]
    src=[HERE/(name+".c"),"libkernels.o",ROOT/"runtime/ace_doorbell.c",ROOT/"runtime/ace_nn_ops.c"]
    if name=="host":
        src.extend([T02/"ace_nn_ops_avx10.o",ROOT/"runtime/ace_kv_pool.c"])
    for key,opts in (("sde",[]),("o3",["-static","-DACE_GEM5_DOORBELL","-DACE_DOORBELL_VA="+WIDE])):
        command(["gcc",*flags,*opts,*src,"-lm","-o",name+"-"+key],out)

def test(out):
    command([os.environ["ACE_SDE"],"-future-ag","--","./check-sde"],out,out/"check-sde.log")
    msg=(out/"check-sde.log").read_text()
    assert "XSMM_OK" in msg and "outputs=905216" in msg, msg
    print(msg.strip(),flush=True)
    path=out/"compat"
    path.mkdir()
    command([SIM,"-d",path,SE,*MACHINE["mapping"],out/"check-o3"],out,path/"run.log")
    msg=(path/"guest.bin").read_text()
    assert "XSMM_OK" in msg and "outputs=2176" in msg
    print(msg.strip(),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("lib",type=Path)
    ap.add_argument("stage",choices=["verify","host"])
    ap.add_argument("--small",type=int,choices=[2,16],default=2)
    args=ap.parse_args()
    lib=args.lib.resolve()
    out=lib/("xsmm%d"%args.small)
    if args.stage=="verify":
        gen(out,lib,args.small)
        build(out,lib,"check")
        test(out)
    else:
        assert "XSMM_OK" in (out/"compat/guest.bin").read_text()
        build(out,lib,"host")
