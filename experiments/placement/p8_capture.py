"""Capture one pinned O3 run per process. A receipt records completion, not acceptance."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import p8_fixture as fx
from p8_fixture import b, require

RAW = ("stats.txt", "summary.json", "config.ini", "guest.bin", "run.log")


def mapping(f):
    win = f["window"]
    return ["--addressed-pim", "--dram", "ddr5_4ch", "--placement", "shared_ddr",
            "--prefill-channels", "2", "--wide-pim", "--wide-mmio",
            "--pim-window-bytes", str(win), "--mem-size", str(f["mem_gib"])+"GiB",
            "--pim-detail", "--pim-quantum-divisor", "8", "--pim-cacheable-io",
            "--num-cores", "9", "--private-l2", "--max-ticks", "2000000000000",
            "--pim-window-base", str(f["mem_gib"]*fx.GIB-win)]


def identity(out, f, case, arm):
    return dict(fixture=b.digest(out/"fixture.json"), case=case, arm=arm, mapping=mapping(f),
                arguments=fx.guest_args(case, arm, f["window"]),
                acquisition_sha256=b.digest(Path(__file__)))


def receipt(folder, expected):
    data = b.read(folder/"receipt.json")
    require(data["inputs"] == expected and data["returncode"] == 0 and
            data["sha256"] == {n:b.digest(folder/n) for n in RAW}, f"invalid capture {folder}")
    return data


def record(folder, key, cpu, elf, expected_elf):
    import resource
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    host = dict(cpu=cpu, started_ns=time.time_ns())
    b.write(folder/"start.json", dict(inputs=key, host=host))
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ace-p8-o3-") as stage:
        guest = Path(stage)/fx.ELF
        shutil.copy(elf, guest)
        require(b.digest(guest)==expected_elf, "different guest")
        cmd = ["taskset", "-c", str(cpu), b.GEM5, "-d", folder, b.SE,
               *key["mapping"], guest, *key["arguments"]]
        with (folder/"run.log").open("xb") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    host.update(wall_s=round(time.monotonic()-start, 3),
                max_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    data = dict(inputs=key, host=host, returncode=proc.returncode)
    if proc.returncode or not all((folder/n).is_file() for n in RAW):
        b.write(folder/"failure.json", data)
        raise RuntimeError(f"gem5 exit {proc.returncode} or missing files at {folder}")
    data["sha256"] = {n:b.digest(folder/n) for n in RAW}
    b.write(folder/"receipt.tmp", data)
    (folder/"receipt.tmp").replace(folder/"receipt.json")
    print(folder.name, "captured", host, flush=True)


def capture(out, name, arm, cpu, retry=False):
    import fcntl
    require(cpu in os.sched_getaffinity(0), "selected CPU unavailable")
    f, bundle = fx.load(out, True)
    case, = [spec for spec in f["cases"] if spec["case"] == name]
    key = identity(out, f, case, arm)
    root = out/"runs"/name/arm
    root.mkdir(parents=True, exist_ok=True)
    with (root/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempts = sorted(root.glob("attempt-*"))
        done = [a for a in attempts if (a/"receipt.json").exists()]
        if done:
            require(len(done)==1, "multiple completed runs")
            receipt(done[0], key)
            print(name, arm, "already captured", flush=True)
            return
        require(not attempts or retry, "incomplete run retained, inspect before --retry")
        folder = root/f"attempt-{len(attempts)+1:03}"
        elf = bundle/fx.ELF
        record(folder, key, cpu, elf, f["files"][elf.relative_to(out).as_posix()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("case")
    parser.add_argument("arm", choices=fx.MODES)
    parser.add_argument("cpu", type=int)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    capture(args.out.resolve(), args.case, args.arm, args.cpu, args.retry)
