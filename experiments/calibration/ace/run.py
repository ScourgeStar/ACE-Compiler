"""Measure TOP2BF16PS recurrence and initiation intervals in the active gem5 O3 model."""
import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEM5 = ROOT.parent / "gem5"
CHAIN_COUNTS = (1, 2, 4, 8)
LENGTHS = (1024, 4096, 16384)
CORE = "board.processor.cores.core."


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assembly(n):
    """Keep 32 operations and one counted branch per iteration for all n."""
    yield ".p2align 6"
    yield f".globl probe{n}"
    yield f"probe{n}:"
    yield "ldtilecfg (%rdi)"
    for i in range(n+1):
        yield f"vmovups {64*i}(%rsi), %zmm{i}"
    for i in range(n):
        yield f"tilezero %tmm{i}"
    yield "xorl %edi, %edi"
    yield "xorl %esi, %esi"
    yield "testl %r8d, %r8d"
    yield f"jz .Lstart{n}"
    yield ".short 0x040f, 0x005a"  # m5_work_begin(0,0)
    yield f".Lstart{n}:"
    # In this model a bare work_begin allowed an early issue before reset.
    yield "lfence"
    yield f".Lloop{n}:"
    for j in range(32):
        yield f"top2bf16ps %zmm{j%n+1}, %zmm0, %tmm{j%n}"
    yield "decl %ecx"
    yield f"jnz .Lloop{n}"
    yield "testl %r8d, %r8d"
    yield f"jz .Lfinish{n}"
    yield ".short 0x040f, 0x005b"  # m5_work_end(0,0)
    yield f".Lfinish{n}:"
    yield "xorl %eax, %eax"
    yield f".Lextract{n}:"
    for i in range(n):
        yield f"tilemovrow %eax, %tmm{i}, %zmm0"
        yield f"vmovups %zmm0, {1024*i}(%rdx)"
    yield "inc %eax"
    yield "addq $64, %rdx"
    yield "cmpl $16, %eax"
    yield f"jl .Lextract{n}"
    yield "tilerelease"
    yield "vzeroupper"
    yield "ret"


def compile_probe(work, llc):
    # Module assembly keeps the scheduling sequence fixed and uses LLVM's
    # ACEv1 encoder even on hosts without an ACE-capable GNU assembler.
    src, obj, guest = (work / name for name in ("loops.ll", "loops.o", "probe"))
    lines = [".text", *(line for n in CHAIN_COUNTS for line in assembly(n))]
    src.write_text('target triple = "x86_64-unknown-linux-gnu"\n' +
                   "".join(f'module asm "{line}"\n' for line in lines))
    subprocess.run([llc, "-O=3", "-mtriple=x86_64-unknown-linux-gnu", "-mattr=+acev1,+avx10.2",
                    "-verify-machineinstrs", "-filetype=obj", src, "-o", obj], check=True)
    subprocess.run(["gcc", "-O2", "-std=c11", "-static", "-ffp-contract=off", "-Wextra",
                    "-Wall", "-Werror", "-pedantic", "-Wl,-z,noexecstack", HERE / "probe.c",
                    obj, "-o", guest], check=True)
    return guest


def read_roi(directory, ddr5, setting, count):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(directory / "config.ini")
    name, = [s for s in cfg.sections() if cfg[s].get("opClass") == "MatrixOP"]
    op = cfg[name]
    actual = (op.getint("opLat"), op.getint("issueLat"), cfg[name.rsplit(".", 1)[0]].getint("count"))
    require(actual == setting and op.getboolean("pipelined"), f"{directory}: bad FU")
    core = cfg[CORE[:-1]]
    period = cfg[core["clk_domain"]].getint("clock")
    require(period == 500 and core.getint("numPhysMatRegs") == 64 and core["type"] == "BaseO3CPU",
            f"{directory}: expected 2 GHz O3 with 64 tile registers")
    dims = ("ranks_per_channel", "devices_per_rank", "device_bus_width",
            "bank_groups_per_rank", "banks_per_rank", "tCK")
    channels = [cfg[s] for s in cfg.sections() if s.endswith(".dram")]
    expected = (2, 4, 8, 8, 32, 454) if ddr5 else (2, 8, 8, 4, 16, 833)
    require(len(channels) == (4 if ddr5 else 1) and
            all(tuple(ch.getint(k) for k in dims) == expected for ch in channels),
            f"{directory}: DDR geometry changed")
    if ddr5:
        info = json.loads((directory / "summary.json").read_text())
        require(info["placement"] == "isolated_ch" and info["dram"] == "ddr5_4ch"
                and info["addressed_pim"] and info["pim_detail"], "unexpected pipeline config")
        start, end = info["roi_begin_tick"], info["roi_end_tick"]
    else:
        info = json.loads((directory / "interval.json").read_text())
        (begin, start), (finish, end) = info["events"]
        require((begin, finish) == ("work_begin", "work_end") and info["exit_code"] == 0,
                f"{directory}: unexpected ROI markers")

    text = (directory / "stats.txt").read_text()
    roi = text.split("---------- Begin Simulation Statistics ----------")[1]
    roi = roi.split("---------- End Simulation Statistics", 1)[0]
    v = {k: int(m) for k, m in re.findall(r"^(\S+)\s+(\d+)\s", roi, re.M)}
    cycles = v[CORE+"numCycles"]
    require(end-start == v["simTicks"] == cycles*period and end == v["finalTick"]
            and v["simFreq"] == 10**12, f"{directory}: inconsistent ROI time")
    committed = CORE+"commitStats0.committedInstType::"
    issued = v[CORE+"issuedInstType_0::MatrixOP"]
    require(issued == v[committed+"MatrixOP"] == count, f"{directory}: wrong issued or committed TOP count")
    require(all(v[committed+op] == 0 for op in ("MemRead", "MemWrite", "MatrixMov")),
            f"{directory}: memory or tile movement in ROI")
    require(v["simInsts"] == count + count//32*2 + 4, f"{directory}: changed loop control")
    if ddr5:
        require(not any(info["detail_counters"].values()), "PIM activity in ACE-only test")
    return dict(ops=count, cycles=cycles, roi_ticks=end-start,
                committed_top=v[committed+"MatrixOP"], issued_top=issued,
                fu_busy=v[CORE+"statFuBusy::MatrixOP"])


def measure(sim, guest, out, setting, n, count, ddr5):
    lat, interval, units = setting
    run = out / f"{'ddr5' if ddr5 else 'ddr4'}-{lat}-{interval}-{units}-{n}-{count}"
    run.mkdir()
    params = ([PIPELINE, "--placement", "isolated_ch", "--addressed-pim", "--pim-detail"]
              if ddr5 else [SE, "--scope", "roi", "--cpu", "o3"])
    cmd = [sim, "-d", run, *params, "--ace-top-latency", str(lat),
           "--ace-top-issue-interval", str(interval), "--num-ace-units", str(units),
           guest, "--roi", str(n), str(count)]
    with (run / "run.log").open("w") as log:
        subprocess.run(cmd, check=True, timeout=90, stdout=log, stderr=subprocess.STDOUT)
    result = json.loads((run / "guest.bin").read_text())
    require(result == expected_output(n, count), f"{run}: gem5 result mismatch")
    return read_roi(run, ddr5, setting, count)


def expected_output(n, count):
    return dict(chains=n, ops=count, verified=256*n, max_abs_error=0)


SE = GEM5 / "configs/ace/se_o3.py"
PIPELINE = ROOT / "experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"
BASE = (8, 2, 1)
CASES = [(False, BASE, n) for n in CHAIN_COUNTS] + [
    (False, (12, 2, 1), 1), (False, (8, 4, 1), 8), (False, (8, 2, 2), 8),
    *((True, BASE, n) for n in CHAIN_COUNTS),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory for raw runs and report.json")
    p.add_argument("--simulator", type=Path, default=GEM5 / "build/X86/gem5.fast")
    args = p.parse_args()
    work = args.out.resolve()
    work.mkdir(parents=True)
    llc, sde, sim = Path(os.environ["ACE_LLC"]), Path(os.environ["ACE_SDE"]), args.simulator.resolve()
    guest = compile_probe(work, llc)
    sde_checks = []
    for n in CHAIN_COUNTS:
        for count in LENGTHS:
            stdout = subprocess.check_output([sde, "-future-ag", "--", guest, "--check",
                                              str(n), str(count)], timeout=60)
            result = json.loads(stdout)
            require(result == expected_output(n, count), "SDE mismatch")
            sde_checks.append(result)
    print(f"PASS SDE {len(sde_checks)} register-only probes", flush=True)
    rows = []
    for ddr5, setting, n in CASES:
        lat, interval, units = setting
        samples = [measure(sim, guest, work, setting, n, count, ddr5) for count in LENGTHS]
        slopes = [(b["cycles"]-a["cycles"])/(b["ops"]-a["ops"])
                  for a, b in zip(samples, samples[1:])]
        target = max(lat/n, interval/units)
        slope = (samples[-1]["cycles"] - samples[0]["cycles"])/(LENGTHS[-1]-LENGTHS[0])
        label = "ddr5_4ch" if ddr5 else "ddr4_1ch"
        print(label, setting, n, slopes, "expected", target, flush=True)
        rows.append(dict(memory=label, chains=n, op_lat=lat, issue_lat=interval, units=units,
                         expected_cycles_per_top=target, cycles_per_top=slope,
                         adjacent_slopes=slopes, samples=samples))
    files = [guest, work / "loops.ll", HERE / "probe.c", HERE / "run.py", sim, SE, PIPELINE, llc, sde]
    # Each tested slope is integral. Allow one cycle of endpoint rounding
    # per adjacent difference and retain the complete evidence on mismatch.
    passed = all(abs(slope-row["expected_cycles_per_top"])*(b-a) <= 1
                 for row in rows for slope, a, b in zip(row["adjacent_slopes"],
                                                        LENGTHS[:-1], LENGTHS[1:], strict=True))
    report = dict(passed=passed, scope="gem5 O3 register-only TOP2BF16PS model consistency",
                  sha256={p.name: sha(p) for p in files}, sde=sde_checks,
                  clock_hz=2_000_000_000, physical_tiles=64, pipelined=True,
                  top_flops=1024, committed_memory_and_tile_moves=0, cases=rows)
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    require(passed, "differential timing mismatch, see report.json")
    print(f"PASS gem5 O3 {len(rows) * len(LENGTHS)} ROI measurements")


if __name__ == "__main__":
    main()
