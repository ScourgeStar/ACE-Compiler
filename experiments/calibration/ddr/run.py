"""Run the DDR4/5 2+2 O3 cache and memory controls on the experiment host."""
import argparse
import configparser
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SE = ROOT / "experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"
READS = 65536
LINE = 64
CASES = [("chase", n) for n in (256, 4096, READS)] + [("stream", READS)]
# Per-rank organization, per-device page, and DDR timing in 1 ps ticks.
GEOMETRY = {
    4: dict(devices_per_rank=16, device_bus_width=4, burst_length=8,
            device_rowbuffer_size=512, banks_per_rank=16, bank_groups_per_rank=4,
            tCK=833, tBURST=3332, tREFI=7800000),
    5: dict(devices_per_rank=4, device_bus_width=8, burst_length=16,
            device_rowbuffer_size=1024, banks_per_rank=32, bank_groups_per_rank=8,
            tCK=454, tBURST=3632, tREFI=3900000),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rings(path):
    with path.open("x") as f:
        for n in (256, 4096, 65536):
            f.write(f"_Alignas(4096) static const uint64_t ring{n}[{n}*STRIDE] = {{\n")
            for i in range(n):
                offset = ((1664525*i + 1013904223) % n)*8
                f.write(f"[{i}*STRIDE]={offset},\n")
            f.write("};\n")


def geometry(directory, gen):
    config = configparser.ConfigParser(interpolation=None)
    config.read(directory / "config.ini")
    require(config["board.processor.cores.core"]["type"] == "BaseO3CPU" and
            config["board.clk_domain"]["clock"] == "500" and
            config["board"]["cache_line_size"] == "64", "unexpected clock or line size")
    for name, size, ways in (("l1dcaches", 32768, 8), ("l2cache", 524288, 16)):
        section = config[f"board.cache_hierarchy.{name}"]
        require(section["prefetcher"] == "Null" and int(section["size"]) == size and
                int(section["assoc"]) == ways, f"unexpected cache: {name}")
    expected = dict(GEOMETRY[gen], ranks_per_channel=2, beats_per_clock=2, tCCD_L=5000)
    expected["device_size"] = (2 << 30) // (4*2*expected["devices_per_rank"])
    for i in range(4):
        ctrl = config[f"board.memory.mem_ctrl{i}.dram"]
        base = (i//2) << 30
        require(ctrl["range"] == f"{base}:{base+(1<<30)}:{i%2}:64" and
                ctrl["addr_mapping"] == "RoRaBaCoCh" and ctrl["page_policy"] == "open_adaptive" and
                all(int(ctrl[k]) == v for k, v in expected.items()), f"unexpected channel {i}")
        if i == 0:
            expected.update({k: int(ctrl[k]) for k in ("tRCD", "tCL", "tRP", "tRFC")})
    width = expected["devices_per_rank"] * expected["device_bus_width"]
    require(width*expected["burst_length"] == LINE*8 and
            expected["tBURST"]*2 == expected["burst_length"]*expected["tCK"], "burst mismatch")
    peak = LINE*1000/expected["tBURST"]
    return dict(expected, channel_bits=width, nominal_mt_s=2400 if gen == 4 else 4400,
                peak_gbs_per_channel=peak, host_peak_gbs=2*peak)


def inspect(directory, gen, pattern, n):
    geo = geometry(directory, gen)
    summary = json.loads((directory / "summary.json").read_text())
    require(summary["dram"] == f"ddr{gen}_4ch" and summary["placement"] == "isolated_ch"
            and summary["mem_bytes"] == 2 << 30 and summary["addressed_pim"] == (gen == 5)
            and summary["guest_args"] == [pattern, str(n)]
            and summary["guest_metrics"] == dict(sum=READS*(n-1)*4, reads=READS),
            "wrong profile or guest checksum")
    block = (directory / "stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    block, end, _ = block.partition("---------- End Simulation Statistics")
    stats = {k: int(v) for k, v in re.findall(r"^(\S+)\s+(\d+)\s", block, re.M)}
    ticks = stats["simTicks"]
    cycles = stats["board.processor.cores.core.numCycles"]
    require(end and stats["simFreq"] == 10**12 and
            ticks == cycles*500 == summary["roi_end_tick"]-summary["roi_begin_tick"] and
            stats["finalTick"] == summary["roi_end_tick"], "ROI mismatch")
    channels = []
    for i in range(4):
        base = f"board.memory.mem_ctrl{i}."
        dram = base + "dram."
        reads, writes = stats[dram+"readBursts"], stats[dram+"writeBursts"]
        fwd = stats[base+"bytesReadWrQ"]
        hits = stats[dram+"readRowHits"]
        require(stats[dram+"pimOpsSubmitted"] == 0 and
                stats[dram+"totBusLat"] == reads*geo["tBURST"] and 0 <= hits <= reads and
                stats[base+"readBursts"]*LINE == reads*LINE+fwd and
                (reads+writes)*geo["tBURST"] <= ticks, "inconsistent DRAM traffic or clock")
        if i >= 2:
            require(reads == writes == fwd == 0, "unexpected traffic in the PIM pool")
            continue
        channels.append(dict(read_bursts=reads, write_bursts=writes, read_bytes=reads*LINE,
                             read_gbs=reads*LINE*1000/ticks, forwarded_bytes=fwd,
                             interface_read_bytes=stats.get(dram+"bytesRead::total", 0),
                             row_hits=hits, total_access_ticks=stats[dram+"totMemAccLat"]))
    bursts = sum(c["read_bursts"] for c in channels)
    rate = bursts*LINE*1000/ticks
    # Cold data visits dominate the large ring. Tiny residuals include
    # instruction fetch, the guest stack, and speculative accesses.
    require(abs(bursts-(READS if n == READS else 0)) < READS/100, "cache control failed")
    if n == READS:
        require(all(abs(c["read_bursts"]-READS//2) < READS/100 for c in channels),
                "host channel imbalance")
    l1_misses, l2_misses = (stats.get(f"board.cache_hierarchy.{name}.overallMisses::total", 0)
                            for name in ("l1dcaches", "l2cache"))
    require(abs(l1_misses-(0 if n == 256 else READS)) < READS/100 and
            abs(l2_misses-(READS if n == READS else 0)) < READS/100, "cache misses disagree")
    return geo, dict(pattern=pattern, working_set_bytes=n*LINE, checksum=summary["guest_metrics"]["sum"],
                     cycles=cycles, roi_ticks=ticks, ticks_at_start=summary["roi_begin_tick"],
                     cycles_per_load=cycles/READS, ns_per_load=ticks/1000/READS,
                     payload_gbs=READS*8*1000/ticks, dram_read_gbs=rate,
                     dram_read_fraction=rate/geo["host_peak_gbs"],
                     dram_access_ns=sum(c["total_access_ticks"] for c in channels)/bursts/1000
                     if bursts else None,
                     row_hit_fraction=sum(c["row_hits"] for c in channels)/bursts if bursts else None,
                     l1d_misses=l1_misses, l2_misses=l2_misses, host_channels=channels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--simulator", type=Path, default=ROOT.parent / "gem5/build/X86/gem5.fast")
    args = parser.parse_args()
    out, simulator = args.out.resolve(), args.simulator.resolve()
    out.mkdir(parents=True)
    rings(out/"rings.inc")
    guest = out/"host"
    flags = "-O3 -std=c11 -fno-tree-vectorize -funroll-loops -Wall -Wextra -Werror -pedantic -static"
    subprocess.run(["gcc", *flags.split(), "-DACE_GEM5_DOORBELL", "-I", ROOT/"include", "-I", out,
                    HERE/"host_read.c", ROOT/"runtime/ace_doorbell.c", "-o", guest], check=True)

    def simulate(case):
        gen, pattern, n = case
        dest = out/f"ddr{gen}-{pattern}-{n}"
        runner = SE if gen == 5 else HERE/"ddr4_se.py"
        opts = ["--addressed-pim", "--wide-pim", "--wide-mmio"] if gen == 5 else ["--no-pim"]
        with dest.with_suffix(".log").open("x") as log:
            subprocess.run([simulator, "-d", dest, runner, "--dram", f"ddr{gen}_4ch",
                            "--placement", "isolated_ch", *opts, guest, pattern, str(n)],
                           check=True, stdout=log, stderr=subprocess.STDOUT, timeout=240)
        return gen, *inspect(dest, gen, pattern, n)

    profiles = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for gen, geo, case in pool.map(simulate, [(g, *c) for g in (4, 5) for c in CASES]):
            profile = profiles.setdefault(f"ddr{gen}", dict(geometry=geo, cases=[]))
            require(profile["geometry"] == geo, "inconsistent geometry")
            profile["cases"].append(case)
            print(f"PASS DDR{gen} {case['pattern']} {case['working_set_bytes']//1024} KiB "
                  f"{case['ns_per_load']:.4f} ns/load, {case['dram_read_gbs']:.4f} GB/s DRAM")
    report = dict(simulator_sha256=sha(simulator), guest_sha256=sha(guest), se_sha256=sha(SE),
                  clock_ghz=2, tick_ps=1, host_channels=[0, 1], idle_channels=[2, 3],
                  interleave_bytes=64, address_mapping="RoRaBaCoCh", page_policy="open_adaptive",
                  reads=READS, payload_bytes=READS*8, profiles=profiles)
    (out/"result.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
