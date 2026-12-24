"""Read-only verification of one P8 shared-DDR O3 run, independent of the launcher."""
import configparser
import json
from pathlib import Path
import re

from p71_raw import DDR, ELF, require

MODES = dict(prefill="preonly", decode="deconly", serial="serial0", basic="cross00", aware="cross00")
PHASES = ("norm_us", "qkv_us", "attn_o_us", "reduce_o_us", "ffn_us", "reduce_down_us")
DOOR = "board.cache_hierarchy.pim_doorbell"
DRAMS = [f"board.memory.mem_ctrl{i}.dram" for i in range(4)]
CORES = [f"board.processor.cores{i}.core" for i in range(9)]
DETAIL = set("""pimDetailedCommands pimRankJobs pimBankTouches pimBgTouches pimRowActivations
                pimRowWaves pimBurstBytes pimBankServiceTicks pimPartialOutputs pimReductionAdds
                pimReductionTicks pimKvPublications pimKvVisibleBytes pimKvVisibilityTicks""".split())
RING = set("""pimRingCommands pimMultiVecOps pimCoherenceTicks pimActiveWindowTicks
              pimHostWaitTicks pimTrueOverlapTicks pimPrefillOverlapTicks""".split())


def _unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON field")
    return obj


def _match(actual, expected, label):
    for key, value in expected.items():
        other = actual[key]
        require(type(other) is type(value) and other == value, f"{label}: {key} mismatch")


def _machine(path, raw, args, win, mem):
    _match(raw, dict(guest_args=args, placement="shared_ddr", dram="ddr5_4ch", num_cores=9,
                     cpu_only=False, addressed_pim=True, pim_detail=True, private_l2=True,
                     pim_cacheable_io=True, wide_mmio=True, wide_pim=True, mem_bytes=mem,
                     pim_window_bytes=win, pim_window_pa=mem-win, pim_window_va=0x1000000000,
                     doorbell_pa=mem, doorbell_va=0x2000000000, weight_alias_va=0x3000000000,
                     pim_quantum_divisor=8, detail_parameters=dict(pim_detail=True,
                         pim_reduction_lanes=16, pim_reduction_stage="1ns", pim_kv_fence="20ns")), "machine")
    require(not {"pim_host_turn_ns", "pim_rank_stagger", "pim_dual_row_buffer"} & raw.keys(),
            "unexpected controller override")
    ini = configparser.RawConfigParser()
    with path.open(encoding="utf-8") as stream:
        ini.read_file(stream)
    procs = [ini[s] for s in ini if "executable" in ini[s]]
    require(len(procs) == 1 and re.fullmatch(r"/tmp/ace-p8-o3-[a-z0-9_]{8}/"+ELF, procs[0]["executable"])
            and procs[0]["cmd"].split() == [procs[0]["executable"], *args], "guest command")
    require(ini["board.processor.clk_domain"]["clock"] == ini["board.clk_domain"]["clock"] == "500"
            and {s for s in ini if ini[s].get("type") == "BaseO3CPU"} == set(CORES)
            and {s for s in ini if ini[s].get("type") == "DRAMInterface"} == set(DRAMS), "O3/DDR topology")
    for i, core in enumerate(CORES):
        require(ini[core].getint("numPhysMatRegs") == 64 and ini[core+".decoder"].getboolean("enable_ace_o3")
                and ini[core+".isa"].getboolean("enable_ace_o3")
                and ini.getint(f"board.cache_hierarchy.l2caches{i}", "size") == 512*1024, "ACE/L2")
        units = [(ini[s]["opClass"], ini[s]["opLat"], ini[s]["issueLat"], ini[s]["pipelined"],
                  ini[s.rsplit(".", 1)[0]]["count"]) for s in ini if s.startswith(core+".instQueues.")
                 and ini[s].get("opClass") in ("MatrixOP", "MatrixMov")]
        require(sorted(units) == [("MatrixMov", "1", "1", "true", "1"),
                                  ("MatrixOP", "8", "2", "true", "1")], f"ACE timing core {i}")
    for i, dram in enumerate(DRAMS):
        d = ini[dram]
        fields = dict(DDR, device_size=mem//32, device_rowbuffer_size=1024, pim_quantum_divisor=8,
                      pim_sync_reduce_lat=120000, pim_host_turn_window=0)
        require(all(d.getfloat(k) == v for k, v in fields.items()) and d["range"] == f"0:{mem}:{i}:64:128"
                and d["addr_mapping"] == "RoRaBaCoCh" and d["pim_granularity"] == "rank"
                and d["page_policy"] == "open_adaptive" and d.getboolean("enable_ddr_dimm_pim")
                and d["pim_rank_stagger"] == d["pim_dual_row_buffer"] == "false", f"DDR channel {i}")
    _match(ini[DOOR], dict(type="AcePimDoorbell", drams=" ".join(DRAMS), pio_addr=str(mem),
                           pim_window_base=str(mem-win), pim_window_bytes=str(win), pio_latency="20000",
                           pim_detail="true", pim_cacheable_io="true", pim_clwb_lat_per_line="4000",
                           pim_kv_fence="20000", pim_reduction_lanes="16", pim_reduction_stage="1000"), "doorbell")


def _roi(path):
    stats = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.startswith("---------- Begin Simulation Statistics"):
                break
        for line in lines:
            if line.startswith("---------- End Simulation Statistics"):
                return stats
            require(not line.startswith("---------- Begin Simulation Statistics"), "truncated first ROI")
            if line.startswith(("simTicks ", "simFreq ", "finalTick ", "board.memory.mem_ctrl",
                                DOOR+".", "board.processor.cores")):
                key, val, *_ = line.split()
                require(key not in stats, f"duplicate ROI counter {key}")
                stats[key] = val
    raise ValueError("missing complete first ROI")


def _work(case, arm, cfg):
    h, f, head = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q, k = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    v, m, b = case["valid"], case["padded_m"], case["batch"]
    pos, start, p, d = (case[key] for key in ("pos", "p_start", "p_layers", "d_layers"))
    lanes = case["input_kv"]
    require(arm in MODES and h == q*head and k > 0 and q % k == 0 and head % 32 == 0
            and 0 < v <= 64 and m == (16 if v <= 16 else 32 if v <= 32 else 64)
            and 0 <= start < start+p <= cfg["num_hidden_layers"] and 0 < d <= cfg["num_hidden_layers"]
            and pos >= 0 and case["gate"] is (pos >= 128) and case["groups"] == 1
            and 0 < b == len(lanes) and all(type(n) is int and n > 0 for n in lanes)
            and max(pos+v, max(lanes)+1) <= cfg["max_position_embeddings"], "case or model")
    if arm == "prefill":
        d = 0
    if arm == "decode":
        p = 0
    # Each BF16 outer product commits 16 x 16 x 2 MACs. The final partial
    # token tile is padded for linear projections, including on a 17-row tail.
    kv = k * head
    attn = h * (2*h + 2*kv)
    ffn = 3*h*f
    workers = 4 if m == 16 else 8
    ops = [p*m*ffn//(512*8) + (p*m*attn//(512*workers) if i < workers else 0)
           for i in range(8)] + [0]
    # Q/K/V/O and Gate/Up/Down each scan weights once per group. QK/PV scan
    # each private history including its new row, reusing KV across GQA heads.
    # In panel32 an unpaired final row still reads the burst of its partner.
    rows = sum(n+1 for n in lanes)
    matrix = d * (2*(attn+ffn) + 4*kv*rows)

    # The cacheable doorbell charges each vector separately, including
    # partially filled 64-byte lines. KV publication is a distinct flush.
    def lines(vectors, width, out):
        return (2*vectors*width+63)//64 + (4*vectors*out+63)//64

    weight_lines = sum(lines(b, x, y) for x, y in
                       [(h, h), (h, kv), (h, kv), (h, h), (h, f), (h, f), (f, h)])
    history_lines = k*sum(lines(q//k, head, n+1)+lines(q//k, n+1, head) for n in lanes)
    return dict(per_core_matrix_ops=ops, matrix_ops=sum(ops), commands=d*(7+2*k*b),
                multi_vec_ops=d*(7*(b > 1)+2*k*b*(q > k)), kv_publications=d*b,
                coherence_ticks=4000*d*(weight_lines+history_lines+b*4*kv//64),
                kv_visible_bytes=d*b*4*kv, macs=d*(b*(attn+ffn)+2*h*rows), matrix_bytes=matrix,
                pim_burst_bytes=matrix+d*4*kv*sum((n+1) % 2 for n in lanes))


def _verify(folder, case, arm, cfg, win, mem):
    work = _work(case, arm, cfg)
    lanes, phase = case["input_kv"], int(arm == "aware")
    mode = "cross" if arm in ("basic", "aware") else arm
    args = list(map(str, (MODES[arm], case["valid"], case["batch"], max(lanes), case["pos"],
                          8, 1, "fused", 1, win, phase, case["p_start"], case["p_layers"],
                          case["d_layers"], ",".join(map(str, lanes)))))
    raw = json.loads((folder/"summary.json").read_bytes(), object_pairs_hook=_unique)
    _machine(folder/"config.ini", raw, args, win, mem)
    marker = b"ACE_TP_JSON "
    payload = (folder/"guest.bin").read_bytes()
    require(payload.startswith(marker), "missing guest payload")
    g = json.loads(payload[len(marker):], object_pairs_hook=_unique)
    _match(g, dict(mode=mode, m=case["valid"], valid=case["valid"], padded_m=case["padded_m"],
                   b=len(lanes), s_kv=max(lanes), input_kv=lanes, pos_offset=case["pos"], p_threads=8,
                   d_thread=1, attn_order="fused", dec_batches=1, phase_mode=phase,
                   gate_enabled=int(phase and case["gate"]), p_begin=case["p_start"],
                   p_count=case["p_layers"], d_count=case["d_layers"], commands=work["commands"],
                   independent_decode_requests=0 if mode == "prefill" else len(lanes)), "guest")
    require(all(type(x) is int for x in g["input_kv"]) and g["sink"] == .5, "guest residual or lanes")
    stats = _roi(folder/"stats.txt")

    def count(key):
        require(stats[key].isascii() and stats[key].isdecimal(), f"invalid counter {key}")
        return int(stats[key])

    def channels(key):
        return [count(f"{dram}.{key}") for dram in DRAMS]

    ticks = count("simTicks")
    us = ticks / 1e6
    require(count("simFreq") == 10**12 and count("finalTick") == raw["roi_end_tick"]
            and raw["roi_begin_tick"] > 0 and ticks == raw["roi_end_tick"]-raw["roi_begin_tick"]
            and us == raw["roi_us"] > 0, "ROI clock")
    ctr, ring, rm = raw["detail_counters"], raw["ring_counters"], raw["roi_metrics"]
    for counters, keys in ((ctr, DETAIL), (ring, RING)):
        require(set(counters) == keys and all(type(v) is int and v == count(DOOR+"."+k)
                                             for k, v in counters.items()), "doorbell counters")
    ops = [count(c+".commitStats0.committedInstType::MatrixOP") for c in CORES]
    cycles = [count(c+".numCycles") for c in CORES]
    require(ops == work["per_core_matrix_ops"] and cycles == rm["per_core_cycles"]
            and max(cycles) == rm["num_cycles"] > 0, "ACE MatrixOP distribution or cycles")
    for direction, key in (("read", "bytesRead::total"), ("write", "bytesWritten::total")):
        counts = channels(key)
        require(counts == rm[f"dram_{direction}_bytes_per_ch"] and all(n % 64 == 0 for n in counts)
                and sum(counts) == rm[f"dram_{direction}_bytes_total"], "DDR traffic")
    jobs, refresh = channels("pimOpsSubmitted"), channels("pimRefreshCount")
    misses = sum(channels("pimRefreshDeadlineMisses"))
    quantum = max(channels("pimMaxQuantumTicks"))
    require(not misses and max(abs(n-2*ticks/DDR["tREFI"]) for n in refresh) <= 4
            and jobs == channels("pimChunksCompleted")
            and all(n >= j and 7*(case["d_layers"] if mode != "prefill" else 0) <= j <= 2*work["commands"]
                    for n, j in zip(channels("pimQuantaCompleted"), jobs))
            and sum(jobs) == ctr["pimRankJobs"] == rm["pim_ops_submitted"] == rm["pim_chunks_completed"]
            and bool(quantum) == bool(sum(jobs)) == bool(work["commands"]), "refresh or rank jobs")
    blocked, conflicts = sum(channels("hostPktsBlockedByPim")), sum(channels("pimRowConflictsCaused"))
    require(blocked == rm["host_pkts_blocked_by_pim"] and conflicts == rm["pim_row_conflicts_caused"]
            and sum(channels("pimBusyTicks")) == rm["pim_busy_ticks"]
            and sum(channels("pimWaitHostTicks")) == rm["pim_wait_host_ticks"], "host/PIM contention")
    macs = channels("pimMacOps")
    require(sum(macs) == work["macs"] and sum(channels("pimMatrixBytes")) == work["matrix_bytes"]
            and ctr["pimBurstBytes"] == work["pim_burst_bytes"]
            and ctr["pimKvPublications"] == work["kv_publications"]
            and ctr["pimKvVisibleBytes"] == work["kv_visible_bytes"]
            and ctr["pimKvVisibilityTicks"] == 20000*work["kv_publications"] + 4000*(work["kv_visible_bytes"]//64)
            and ring["pimCoherenceTicks"] == work["coherence_ticks"]
            and ctr["pimDetailedCommands"] == ring["pimRingCommands"] == work["commands"]
            and ring["pimMultiVecOps"] == work["multi_vec_ops"], "PIM MACs, bytes, KV or commands")
    active, overlap = ring["pimActiveWindowTicks"], ring["pimPrefillOverlapTicks"]
    require(type(g["prefill_ovlp_ticks"]) is int and g["prefill_ovlp_ticks"] == overlap
            <= ring["pimTrueOverlapTicks"] <= active <= ticks and bool(active) == bool(work["commands"])
            and (mode == "cross" or not overlap), "PIM overlap")
    times = {k: g[k] for k in (*PHASES, "barrier_us", "prefill_us", "decode_us", "gate_wait_us")}
    # Timers are rounded to 1 ns, barrier time is a subset of each dispatch.
    require(all(type(t) in (int, float) and 0 <= t <= us+.001 for t in times.values())
            and all(bool(g[k]) == (mode != "decode" and (k != "attn_o_us" or g["padded_m"] > 16))
                    for k in (*PHASES, "prefill_us"))
            and bool(g["decode_us"]) == bool(work["commands"]) and g["barrier_us"] <= g["prefill_us"]
            and sum(g[k] for k in PHASES) <= g["prefill_us"]+.004
            and (mode == "cross" or g["prefill_us"]+g["decode_us"] <= us+.001)
            and (g["gate_enabled"] or not g["gate_wait_us"])
            # A streamed PV may still be in flight while the next issue waits.
            and max(g["gate_wait_us"], active/1e6) <= g["decode_us"]+.001, "phase or gate timing")
    return dict(case=case["case"], arm=arm, roi_us=us, host_blk=blocked, row_conf=conflicts,
                overlap_us=overlap/1e6, active_us=active/1e6, refresh_deadline_misses=misses,
                gate_enabled=g["gate_enabled"], refresh=refresh, rank_jobs=jobs, max_quantum_ns=quantum/1000,
                per_channel_macs=macs, dram_read_bytes=rm["dram_read_bytes_per_ch"],
                dram_write_bytes=rm["dram_write_bytes_per_ch"], **times, **work)


def verify(folder, case, arm, cfg, win_bytes, mem_gib):
    """Read one gem5 -d directory. The caller owns artifact hashes and run receipts."""
    try:
        return _verify(Path(folder), case, arm, cfg, win_bytes, mem_gib << 30)
    except (KeyError, TypeError, ValueError, configparser.Error) as exc:
        raise ValueError(f"{folder}: {exc}") from exc
