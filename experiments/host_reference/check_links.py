"""Validate the code actually tested and linked. Does not execute any kernel."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from verify import HERE, P93, check, read, sha

ROOT=HERE.parents[1]

def linked(exe,exports):
    info=subprocess.check_output(["readelf","-SW",exe],text=True)
    sec=re.search(r"\[\s*(\d+)\]\s+\.text\s+PROGBITS\s+([a-fA-F0-9]+)\s+([a-fA-F0-9]+)",info)
    check(sec,"missing .text")
    idx,addr,off=sec.groups()
    data=exe.read_bytes()
    syms=subprocess.check_output(["readelf","-Ws",exe],text=True)
    check(not re.search(r"\b(?:ace_ring_submit|ace_addressed_publish|model_[a-z_]*proj)\b",syms),
          "unexpected offload or project projection")
    result={}
    for name,meta in exports.items():
        match=re.findall(r"^\s*\d+:\s+([0-9a-f]+)\s+(\d+)\s+FUNC\s+GLOBAL\s+DEFAULT\s+"
                         +idx+r"\s+"+re.escape(name)+r"$",syms,re.M)
        check(len(match)==1,"missing or duplicate "+name)
        address,length=match[0]
        start=int(address,16)-int(addr,16)+int(off,16)
        code=data[start:start+int(length)]
        digest=hashlib.sha256(code).hexdigest()
        check(digest==meta["sha256"],f"{exe.name} {name} differs from export")
        result[name]=digest
    return result

def audit(directory):
    launch=read(directory/"w3b/launch.json")
    exports=read(directory/"exports.json")
    check(len(exports)==8 and launch["exports"]==exports,"LIBXSMM exports")
    check(launch["libxsmm_commit"]=="31a5bfaa335a7a9156077c425d7455048a021887","library version")
    check(sha(directory.parent/"libxsmm.tar.gz")==launch["tar_sha256"],"archive identity")
    check(sha(directory.parent/"export")==launch["exporter_sha256"],"exporter identity")
    for filename,value in launch["source_sha256"].items():
        check(sha(ROOT/filename)==value,"source drift "+filename)
    for filename,value in launch["artifacts_sha256"].items():
        check(sha(directory/filename)==value,"artifact drift "+filename)
    freeze=read(P93/"frozen/freeze.json")
    bundle=Path(freeze["bundle_path"])
    check(sha(bundle/"ace_nn_ops_avx10.o")==launch["vector_ops_sha256"],"host vector primitives")
    check(sha(bundle/"manifest.json")==freeze["bundle_sha256"],"model identity")
    for name,spec in exports.items():
        check(spec["sha256"]==sha(directory/(name+".bin")),name)
    earlier=read(ROOT/"experiments/calibration/projection/result.json")
    check(exports["xsmm_r32_k3584_n512"]["sha256"]==earlier["files"]["tile.bin"],
          "historical projection calibration")
    files=("check-sde","check-o3","host-sde","host-o3")
    links={exe:linked(directory/exe,exports) for exe in files}
    check(all(v==links["host-o3"] for v in links.values()),"functional / timing code mismatch")
    return dict(libxsmm_commit=launch["libxsmm_commit"],libxsmm_source_sha256=launch["tar_sha256"],
                vector_primitives_sha256=launch["vector_ops_sha256"],
                linked_files={exe:sha(directory/exe) for exe in files},matched_symbols=links["host-o3"],
                same_calibration_symbol="xsmm_r32_k3584_n512",all_matched=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path,help=".../xsmm16")
    print(json.dumps(audit(p.parse_args().directory),indent=2))
