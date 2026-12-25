"""One short, isolated 7B Prefill layer using unmodified P8 guests and checks."""
import argparse
import os
from pathlib import Path

import p8_capture as cap
import p8_verify
from p8_collect import WORK
from p8_fixture import b, build, load, require, ELF

# No Decode work. One valid lane for the common P8 command line.
SPEC = dict(case="m16_first", valid=16, padded_m=16, pos=0, p_start=0, p_layers=1,
            d_layers=1, groups=1, batch=1, input_kv=[16], gate=False)
PLANS = {"base": (256, False), "n0": (0, False), "single": (256, True)}


def prepare(root, name):
    out = root/name
    nb, full = PLANS[name]
    build(out, "7b", tensor_n_block=nb, tensor_prefer_single_k=full)


def measure(root, name):
    out = root/name
    f, bundle = load(out, True)
    key = cap.identity(out, f, SPEC, "prefill")
    cpu = min(os.sched_getaffinity(0))
    elf = bundle/ELF
    cap.record(out/"prefill", key, cpu, elf, f["files"][elf.relative_to(out).as_posix()])


def private_misses(path):
    """Sum over the eight Prefill cores in the first (work) ROI only."""
    values = {}
    with path.open() as stream:
        for line in stream:
            if line.startswith("---------- Begin Simulation Statistics"):
                break
        for line in stream:
            if line.startswith("---------- End Simulation Statistics"):
                break
            if line.startswith("board.cache_hierarchy.l2caches") and ".overallMisses::total " in line:
                name, count, *_ = line.split()
                require(name not in values, "duplicate private cache counter")
                values[name] = int(count)
    return sum(values[f"board.cache_hierarchy.l2caches{i}.overallMisses::total"] for i in range(8))


def collect(root):
    results = {}
    for name, (nb, full) in PLANS.items():
        out = root/name
        f, bundle = load(out)
        cfg = b.read(bundle/"plan.json")
        require(cfg["tensor_n_block"] == nb and cfg.get("tensor_prefer_single_k", False) is full
                and "tensor_panel32_groups" not in cfg, "wrong schedule")
        inputs = b.read(bundle/"receipt.json")
        require(all(b.digest(bundle/k) == v for k,v in inputs["sha256"].items()), "changed kernel")
        folder = out/"prefill"
        receipt = cap.receipt(folder, cap.identity(out, f, SPEC, "prefill"))
        row = p8_verify.verify(folder, SPEC, "prefill", f["cfg"], f["window"], f["mem_gib"])
        row.update(guest=b.digest(bundle/ELF), provenance=inputs["inputs"]["provenance"],
                   prefill_l2_misses=private_misses(folder/"stats.txt"),
                   receipt_sha256=b.digest(folder/"receipt.json"), raw_sha256=receipt["sha256"],
                   host_dram_mib=sum(row["dram_read_bytes"]+row["dram_write_bytes"])/2**20)
        if results:
            require(all(results["base"][k] == row[k] for k in (*WORK,"provenance")), "unequal work/build")
        results[name] = row
    return dict(scope="One 7B-dimension zero-projection Prefill body layer. No Decode or service times.",
                spec=SPEC, plans=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=(*PLANS, "collect"))
    phase = ap.add_mutually_exclusive_group()
    phase.add_argument("--build-only", action="store_true")
    phase.add_argument("--capture-only", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    if args.action == "collect":
        require(not (args.build_only or args.capture_only), "collect does not build or capture")
        b.write(root/"measured.json", collect(root))
    else:
        if not args.capture_only:
            prepare(root, args.action)
        if not args.build_only:
            measure(root, args.action)
