"""Read-only cross-check of P7 raw artifacts. Never dispatch or repair runs."""
import configparser
import json
import re

from bench_p6_7b import BUNDLES, MEM_BYTES, QWEN7B_2L_CFG, WIN_BYTES
from ace_compiler.framework import digest, read, require

ELF = "qwen7b-tp-gem5"
DDR = dict(ranks_per_channel=2, banks_per_rank=32, bank_groups_per_rank=8,
           tREFI=3900000, tRFC=295000, tCK=454, device_bus_width=8, devices_per_rank=4,
           pim_cmd_launch_lat=150000, pim_internal_bw_mult=4, pim_gflops_per_rank=128)


def receipt(folder, inputs, names):
    # Always use caller-supplied filenames, never paths from untrusted JSON.
    data = read(folder/"receipt.json")
    require(data == dict(inputs=inputs, sha256={n: digest(folder/n) for n in names}),
            f"receipt mismatch at {folder}")
    return digest(folder/"receipt.json")


def check_machine(path, row, raw, args):
    shared = row["placement"] == "shared"
    d2 = "--pim-quantum-divisor" in row["sim_extra"]
    dual = "--pim-dual-row-buffer" in row["sim_extra"]
    base = MEM_BYTES-WIN_BYTES if shared else (MEM_BYTES//2 if row["placement"] == "full"
                                              else (MEM_BYTES-WIN_BYTES)//2)
    require(raw["guest_args"] == args and raw["num_cores"] == 9 and not raw["cpu_only"]
            and raw["dram"] == "ddr5_4ch" and raw["mem_bytes"] == MEM_BYTES
            and raw["placement"] == ("shared_ddr" if shared else "isolated_ch")
            and raw["pim_window_pa"] == base and raw["pim_window_bytes"] == WIN_BYTES
            and raw["pim_quantum_divisor"] == (2 if d2 else 8)
            and all(raw[k] for k in ("addressed_pim", "pim_detail", "private_l2", "pim_cacheable_io",
                                     "wide_mmio", "wide_pim")), "unexpected machine or guest")
    cfg = configparser.RawConfigParser()
    cfg.read(path)
    guests = [cfg[s] for s in cfg if "executable" in cfg[s]]
    require(len(guests) == 1 and re.fullmatch(r"/tmp/ace-p7-o3-[a-z0-9_]{8}/"+ELF, guests[0]["executable"])
            and guests[0]["cmd"].split() == [guests[0]["executable"], *args], "guest command")
    for i in range(9):
        require(cfg[f"board.processor.cores{i}.core"]["type"] == "BaseO3CPU"
                and cfg.getint(f"board.cache_hierarchy.l2caches{i}", "size") == 512*1024, "CPU/L2")
    for i in range(4):
        d = cfg[f"board.memory.mem_ctrl{i}.dram"]
        lo = i//2 * (MEM_BYTES//2)
        span = f"0:{MEM_BYTES}:{i}:64:128" if shared else f"{lo}:{lo+MEM_BYTES//2}:{i%2}:64"
        require(all(d.getfloat(k) == v for k, v in DDR.items()) and d["range"] == span
                and d["addr_mapping"] == "RoRaBaCoCh" and d["pim_granularity"] == "rank"
                and d.getboolean("enable_ddr_dimm_pim") and not d.getboolean("pim_rank_stagger")
                and d.getboolean("pim_dual_row_buffer") == dual
                and d.getint("pim_quantum_divisor") == (2 if d2 else 8)
                and d.getint("pim_host_turn_window") == (1200000 if d2 else 0), f"DDR mismatch ch{i}")


def first_roi(path):
    roi = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("---------- Begin Simulation Statistics"):
                break
        for line in stream:
            if line.startswith("---------- End Simulation Statistics"):
                return roi
            if line.startswith(("simTicks ", "simFreq ", "board.memory.mem_ctrl",
                                "board.cache_hierarchy.pim_doorbell.", "board.processor.cores")):
                name, value, *_ = line.split()
                require(name not in roi, f"duplicate ROI statistic {name}")
                roi[name] = value
    raise ValueError("missing complete first ROI")


def check_work(r, raw, guest, stats, macs):
    ctr, ring, rm = raw["detail_counters"], raw["ring_counters"], raw["roi_metrics"]
    ticks = raw["roi_end_tick"]-raw["roi_begin_tick"]
    require(int(stats["simFreq"]) == 10**12 and ticks == int(stats["simTicks"])
            and ticks/1e6 == raw["roi_us"] == r["roi_2l_us"], "ROI clock")
    require(all(int(stats["board.cache_hierarchy.pim_doorbell."+k]) == v
                for k, v in {**ctr, **ring}.items()), "doorbell totals")
    require([int(stats[f"board.processor.cores{i}.core.commitStats0.committedInstType::MatrixOP"])
             for i in range(9)] == r["per_core_matrix_ops"], "committed MatrixOP")

    def channels(stat, cast=int):
        return [cast(stats[f"board.memory.mem_ctrl{i}.dram.{stat}"]) for i in range(4)]

    for direction, name, key in (("read", "bytesRead::total", "dram_rd_mib"),
                                 ("write", "bytesWritten::total", "dram_wr_mib")):
        counts = channels(name)
        require(counts == rm[f"dram_{direction}_bytes_per_ch"] and
                sum(counts) == rm[f"dram_{direction}_bytes_total"] == r[key]*(1 << 20), "DDR bytes")
    refresh = channels("pimRefreshCount")
    require(max(abs(n-2*ticks/DDR["tREFI"]) for n in refresh) <= 4
            and not any(channels("pimRefreshDeadlineMisses"))
            and max(channels("pimMaxQuantumTicks"))/1000 == r["max_quantum_ns"]
            and sum(channels("busUtil", float))/4 == r["bus_util_pct"]
            and sum(channels("avgQLat", float))/4/1000 == r["avg_q_lat_ns"], "DDR timing")
    jobs = channels("pimOpsSubmitted")
    require(jobs == channels("pimChunksCompleted") and
            sum(jobs) == ctr["pimRankJobs"] == rm["pim_ops_submitted"] == rm["pim_chunks_completed"]
            and sum(channels("hostPktsBlockedByPim")) == rm["host_pkts_blocked_by_pim"] == r["host_blk"]
            and sum(channels("pimRowConflictsCaused")) == rm["pim_row_conflicts_caused"] == r["row_conf"]
            and rm["l2_misses"] == r["l2_misses"] and rm["l2_writebacks"] == r["l2_wb"]
            and rm["per_core_cycles"][:8] == r["p_cycles"], "host or rank counters")
    n = r["independent_decode_requests"]
    commands = (14*r["dec_batches"] + 16*n) if n else 0
    mac_counts = channels("pimMacOps")
    require(sum(mac_counts) == n*(macs + 4*3584*(r["s_kv"]+1))
            and sum(channels("pimMatrixBytes")) + 4096*n == ctr["pimBurstBytes"] == r["pim_burst_mib"]*(1 << 20)
            and commands == guest["commands"] == ring["pimRingCommands"] == ctr["pimDetailedCommands"]
            and ctr["pimKvPublications"] == 2*n and ctr["pimKvVisibleBytes"] == 4096*n, "MAC, KV or command count")
    require(guest["prefill_ovlp_ticks"] == ring["pimPrefillOverlapTicks"] <= ring["pimTrueOverlapTicks"]
            <= ring["pimActiveWindowTicks"] and ring["pimActiveWindowTicks"]/1e6 == r["active_2l_us"]
            and guest["prefill_ovlp_ticks"]/1e6 == r["pre_ovlp_2l_us"], "overlap")
    return dict(commands=commands, kv_publications=2*n, kv_visible_bytes=4096*n,
                macs=mac_counts, rank_jobs=jobs, refresh=refresh)


def verify(build, archives, macs):
    runs, sources, bundles = {}, {}, {}
    for suite, rows in archives.items():
        roots = [p.parent for p in (build/suite).glob("experiment-*/provenance.json")
                 if digest(p) == rows[0]["provenance_sha256"]]
        require(len(roots) == 1, f"{suite}: expected one matching experiment")
        root = roots[0]
        prov = read(root/"provenance.json")
        cfg = root/f"qwen2.5_7b_2l_{suite}.json"
        require(prov["runner"] == "bench_p7_contention.py" and read(cfg) == QWEN7B_2L_CFG,
                f"{suite}: experiment inputs")
        sources[suite] = {k: prov[k] for k in ("revision", "dirty", "tools")}
        for r in rows:
            tag, name = r["tag"], r["bundle"]
            folder = root/f"bundle_{name}"
            if folder not in bundles:
                inputs = dict(provenance=r["provenance_sha256"], config=digest(cfg), build=BUNDLES[name])
                bundles[folder] = receipt(folder, inputs, ["manifest.json", "config.json", "plan.json", ELF])
                manifest = read(folder/"manifest.json")
                require(manifest["source"] == "zero-timing" and manifest["timing_only"]
                        and (folder/"weights.bin").read_bytes() == b"ACEZWT00"
                        and digest(folder/ELF) == r["elf_sha256"], f"{tag}: bundle identity")
            run = root/"runs"/tag
            args = list(map(str, (r["mode"], r["m"], r["b"], r["s_kv"], r["pos_offset"], 8, 1,
                                  "fused", r["dec_batches"], WIN_BYTES, r["phase_mode"])))
            inputs = dict(bundle=bundles[folder], elf=r["elf_sha256"], guest_args=args, placement=r["placement"],
                          cores=9, phase_mode=r["phase_mode"], sim_extra=r["sim_extra"])
            sha = receipt(run, inputs, ["summary.json", "stats.txt", "guest.bin", "config.ini"])
            raw = read(run/"summary.json")
            payload = (run/"guest.bin").read_bytes()
            require(payload.startswith(b"ACE_TP_JSON "), f"{tag}: missing guest marker")
            guest = json.loads(payload[len(b"ACE_TP_JSON "):])
            expected = {k: r[k] for k in ("mode", "m", "b", "s_kv", "pos_offset", "phase_mode",
                                           "dec_batches", "independent_decode_requests", "gate_wait_us")}
            expected.update(r["phase_prof"], attn_order="fused", p_threads=8, d_thread=1)
            require(all(guest[k] == v for k, v in expected.items()), f"{tag}: guest payload")
            try:
                check_machine(run/"config.ini", r, raw, args)
                counters = check_work(r, raw, guest, first_roi(run/"stats.txt"), macs)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{tag}: {exc}") from exc
            runs[tag] = dict(receipt_sha256=sha, **counters)
    return dict(sources=sources, bundles=len(bundles), ddr=DDR, runs=runs)
