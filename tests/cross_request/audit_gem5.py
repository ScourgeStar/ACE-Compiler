"""Check the numerical fixture against first-ROI gem5 statistics and geometry."""
import configparser
import json
import re

from audit import digest, require
from mapping import expected_work


def counters(directory, mask, configs):
    roi = (directory / "stats.txt").read_text().split(
        "---------- Begin Simulation Statistics ----------", 1)[1].split(
        "---------- End Simulation Statistics", 1)[0]
    stats = {k: int(v) for k, v in re.findall(r"^(\S+)\s+(\d+)\s", roi, re.M)}
    ticks = stats["simTicks"]
    ops = stats["board.processor.cores.core.commitStats0.committedInstType::MatrixOP"]
    require(stats["simFreq"] == 10**12 and ticks > 0, "invalid timebase")
    # 6 padded chunks, 2 layers, each TOP2BF16PS performs 16*16*2 MACs.
    require(ops == 6*2*64*196608//512, "unexpected ACE work")
    config = configparser.ConfigParser(interpolation=None, strict=False)
    config.read(directory / "config.ini")
    require(config["board"]["mem_ranges"] == "0:2147483648", "wrong guest size")
    fields = ("device_size devices_per_rank ranks_per_channel banks_per_rank "
              "bank_groups_per_rank device_rowbuffer_size tREFI tRFC tRP tBURST "
              "pim_granularity pim_internal_bw_mult pim_gflops_per_rank "
              "pim_cmd_launch_lat pim_sync_reduce_lat pim_dual_row_buffer addr_mapping").split()
    work = expected_work(mask)
    report = []
    for i in range(4):
        key = f"board.memory.mem_ctrl{i}.dram"
        conf = config[key]
        geometry = {k: conf[k] for k in fields}
        require(configs.setdefault("geometry", geometry) == geometry and
                conf.getboolean("enable_ddr_dimm_pim"), "hardware mismatch")
        ranks = int(conf["ranks_per_channel"])
        interval = int(conf["tREFI"])
        require(ranks == 2 and conf["pim_granularity"] == "rank" and
                conf["addr_mapping"] == "RoRaBaCoCh" and int(conf["banks_per_rank"]) == 32 and
                int(conf["device_rowbuffer_size"])*int(conf["devices_per_rank"]) == 4096,
                "wrong PIM geometry")
        limit = interval - int(conf["tRFC"]) - int(conf["tRP"])
        selected = int(bool(mask & (1 << i)))

        def counter(field):
            return stats[key + ".pim" + field]

        expected = work[i]
        for field, val in expected.items():
            require(counter(field) == val, f"{directory} ch{i} {field}: {counter(field)} != {val}")
        require(counter("RefreshDeadlineMisses") == 0 and
                abs(counter("RefreshCount")/ranks - ticks/interval) <= 2 and
                counter("MaxRefreshDelayTicks") < limit and counter("MaxQuantumTicks") < limit,
                f"{directory} ch{i} refresh or quantum failure")
        require(not selected or min(counter("DqBusTicks"), counter("CaBusCmds"),
                                    counter("MaxQuantumTicks")) > 0, "missing bus work")
        report.append({field: counter(field) for field in [
            *expected, "RefreshCount", "RefreshDeadlineMisses", "MaxQuantumTicks",
            "MaxRefreshDelayTicks", "DqBusTicks", "CaBusCmds", "WaitRefreshTicks"]})
    return dict(roi_ticks=ticks, matrix_ops=ops, pim_by_channel=report)


def compare(d, full, compact, plan, check_guest):
    mask = plan["pim_channel_mask"]
    placement = "isolated_ch" if mask == 12 else "shared_ddr"
    config = dict(guest_sha256=digest(d / "run_gem5"), tick_unit="ps", placement=placement,
                  workload="Three simultaneous requests, two layers, two Decode steps each")
    cases = {}
    for timing in (False, True):
        for policy in ("plan", "serial"):
            name = ("timed_" if timing else "gem_") + policy
            out = d / name
            require((d / f"{name}.bin").read_bytes() == (compact if timing else full),
                    f"{name}: SDE and gem5 disagree")
            log = (d / f"{name}.log").read_text(errors="replace")
            require(not re.search(r"fatal:|panic:|WARNING: .*bank", log, re.I),
                    f"{name}: simulator error or bank warning")
            summary = json.loads((out / "summary.json").read_text())
            require(summary["addressed_pim"] and summary["dram"] == "ddr5_4ch"
                    and summary["placement"] == placement, "wrong mapping")
            g = summary["guest_metrics"]
            paired = check_guest(g, plan, policy, timing)
            require((g["in_flight_ticks"] > 0) == paired and g["publish_ticks"] > 0 and
                    (g["validation_readback_ticks"] == 0) == timing, "inconsistent profiling")
            case = counters(out, mask, config)
            require(round(summary["roi_us"]*1e6) == case["roi_ticks"], "wrong ROI")
            ts = g["token_ticks"]
            require(len(ts) == 3 and all(0 < a < b < c <= case["roi_ticks"] for a, b, c in ts),
                    "invalid token timeline")
            if timing:
                case.update(ttft_us=[a / 1e6 for a, _, _ in ts],
                            itl_us=[[(b-a) / 1e6, (c-b) / 1e6] for a, b, c in ts])
                print(f"{name}: {case['roi_ticks']/1e9:.6f} ms")
            cases[name] = dict(case, guest=g, matches_sde=True)
    return dict(gem5=config, cases=cases,
                serial_over_plan=cases["timed_serial"]["roi_ticks"]/cases["timed_plan"]["roi_ticks"])
