"""Check the first gem5 statistics dump against the P92 transfer frozen before timing."""
import argparse
import configparser
import json
from math import isclose
from pathlib import Path
import re

from ace_compiler.framework import digest, read, require
from ace_compiler.joint import KERNELS, MODES
from ace_compiler.tensor_audit import read_roi_counters
from transfer import HERE, MAPPING, MEM, POLICY, WIN, WINDOW, arguments

CHANNEL_KEYS = (
    "pimOpsSubmitted", "pimChunksCompleted", "pimQuantaCompleted", "pimMaxQuantumTicks",
    "pimWaitRefreshTicks", "pimRefreshYields", "pimRefreshCount", "pimMaxRefreshDelayTicks",
    "pimRefreshDeadlineMisses", "pimHostTurns", "pimDqBusTicks", "pimMacOps", "pimMatrixBytes",
    "pimBusyTicks", "pimWaitHostTicks", "pimRowConflictsCaused", "hostPktsBlockedByPim",
    "pimCaBusCmds", "pimDqTransferBytes", "bytesRead::total", "bytesWritten::total",
)
DRAM = dict(ranks_per_channel="2", banks_per_rank="32", bank_groups_per_rank="8",
            pim_granularity="rank", pim_dual_row_buffer="false", pim_rank_stagger="false",
            pim_host_turn_window="0", pim_gflops_per_rank="128.0", pim_internal_bw_mult="4.0",
            pim_quantum_divisor="8", pim_cmd_launch_lat="150000", pim_sync_reduce_lat="120000",
            tRFC="295000", tREFI="3900000", tCK="454", tBURST="3632",
            device_bus_width="8", devices_per_rank="4")
DOORBELL = dict(pim_detail="true", pim_cacheable_io="true", pim_kv_fence="20000",
                pim_clwb_lat_per_line="4000", pim_reduction_stage="1000", pim_reduction_lanes="16",
                pim_window_base=str(MEM-WIN), pim_window_bytes=str(WIN))


def hardware(path, cmd):
    ini = configparser.ConfigParser(interpolation=None)
    ini.optionxform = str
    ini.read_string(path.read_text())
    def matches(section, **fields):
        require(all(ini[section].get(k) == v for k, v in fields.items()), "unexpected " + section)
    matches("board", cache_line_size="64", mem_mode="timing")
    for prefix in ("board", "board.processor"):
        matches(prefix+".clk_domain", clock="500")
    for i in range(9):
        matches(f"board.cache_hierarchy.l2caches{i}", size="524288", assoc="16")
        matches(f"board.processor.cores{i}.core", type="BaseO3CPU")
    require([s for s in ini if re.fullmatch(r"board\.memory\.mem_ctrl\d+\.dram", s)] ==
            [f"board.memory.mem_ctrl{i}.dram" for i in range(4)], "expected four channels")
    for i in range(4):
        matches(f"board.memory.mem_ctrl{i}.dram", **DRAM)
    matches("board.cache_hierarchy.pim_doorbell", **DOORBELL)
    matches("board.processor.cores0.core.workload", cmd=" ".join(cmd))


def roi(folder, s):
    path = folder/"stats.txt"
    block = path.read_text().partition("---------- Begin Simulation Statistics ----------")[2]
    block, end, _ = block.partition("---------- End Simulation Statistics")
    require(end and "Begin Simulation Statistics" not in block, "incomplete first ROI dump")
    raw = {}
    for k, v in re.findall(r"^(\S+)\s+(\d+)\s", block, re.M):
        if k.startswith(("board.memory.mem_ctrl", "board.cache_hierarchy.pim_doorbell.")) or k in (
                "simTicks", "finalTick", "simFreq"):
            require(k not in raw, "duplicate counter " + k)
            raw[k] = int(v)
    ticks = raw["simTicks"]
    require(raw["simFreq"] == 10**12 and ticks == s["roi_end_tick"] - s["roi_begin_tick"]
            and raw["finalTick"] == s["roi_end_tick"] and abs(ticks/1e6 - s["roi_us"]) < 1e-6,
            "ROI marker or clock mismatch")
    ch = {k: [raw[f"board.memory.mem_ctrl{i}.dram.{k}"] for i in range(4)] for k in CHANNEL_KEYS}
    require(not any(ch["pimRefreshDeadlineMisses"]) and min(ch["pimRefreshCount"]) > 0,
            "refresh accounting failed")
    require(ch["pimOpsSubmitted"] == ch["pimChunksCompleted"], "outstanding rank work")
    for group in ("detail_counters", "ring_counters"):
        for k, v in s[group].items():
            require(raw["board.cache_hierarchy.pim_doorbell."+k] == v, "doorbell mismatch " + k)
    for k, key in (("dram_read_bytes", "bytesRead::total"), ("dram_write_bytes", "bytesWritten::total")):
        require(ch[key] == s["roi_metrics"][k+"_per_ch"] and
                sum(ch[key]) == s["roi_metrics"][k+"_total"], "host traffic mismatch")
    require(sum(ch["pimOpsSubmitted"]) == s["detail_counters"]["pimRankJobs"], "rank job mismatch")
    return ticks, ch, read_roi_counters(path, 9)


def one(folder, policy, frozen):
    launch = read(folder/"launch.json")
    cmd = launch["command"]
    args = arguments(policy)
    require(launch["freeze_sha256"] == digest(folder.parent/"freeze.json") and
            cmd[1] == "-d" and Path(cmd[2]).name == policy and Path(cmd[3]).name == "se_ace_pim.py"
            and Path(cmd[4+len(MAPPING)]).name == "qwen7b-tp-gem5" and
            cmd[4:4+len(MAPPING)] == frozen["mapping"] == MAPPING and cmd[5+len(MAPPING):] == args and
            frozen["args"][policy] == args, "invocation mismatch")
    hardware(folder/"config.ini", cmd[4+len(MAPPING):])
    s = read(folder/"summary.json")
    require(s["guest_args"] == args and s["addressed_pim"] and s["private_l2"]
            and s["num_cores"] == 9 and s["dram"] == "ddr5_4ch" and s["placement"] == "shared_ddr"
            and s["pim_cacheable_io"] and s["pim_quantum_divisor"] == 8 and s["pim_detail"]
            and s["pim_window_pa"] == MEM-WIN and s["pim_window_bytes"] == WIN and
            s["mem_bytes"] == MEM and not s["cpu_only"], "summary hardware mismatch")
    rows = [line.split("ACE_TP_JSON ", 1)[1] for line in (folder/"guest.bin").read_text().splitlines()
            if "ACE_TP_JSON " in line]
    require(len(rows) == 1, "missing or duplicate guest record")
    ticks, ch, counts = roi(folder, s)
    return dict(roi_ticks=ticks, guest=json.loads(rows[0]), counts=counts, by_channel=ch,
                doorbell=s["detail_counters"], ring=s["ring_counters"], job=launch["job"],
                sha256={n: digest(folder/n) for n in
                        ("config.ini", "summary.json", "guest.bin", "launch.json", "stats.txt")})


def summarize(frozen, policy, a):
    """Same dispatch, work and clock checks on the raw and portable paths."""
    g, ticks = a["guest"], a["roi_ticks"]
    ch, counts, dc, rc = a["by_channel"], a["counts"], a["doorbell"], a["ring"]
    observed = [g[k] for k in ("m", "b", "s_kv", "pos_offset", "p_threads", "d_thread",
                               "attn_order", "dec_batches", "p_begin", "p_count", "d_count", "input_kv")]
    require(observed == [13, 2, 1536, 64, 8, 1, "fused", 1, 24, 4, 28, [1024, 1536]]
            and g["padded_m"] == 16 and g["independent_decode_requests"] == 2
            and g["mode"] == "cross" and not g["phase_mode"] and not g["gate_enabled"]
            and g["gate_wait_us"] == 0 and g["sink"] == 0.5, "guest work or dispatch mismatch")
    w = frozen["expected"]
    require(not any(ch["pimRefreshDeadlineMisses"]) and min(ch["pimRefreshCount"]) > 0
            and ch["pimOpsSubmitted"] == ch["pimChunksCompleted"], "incomplete PIM or refresh work")
    require(counts == w["ace"]["per_core"] and sum(ch["pimMacOps"]) == w["pim_macs"],
            "observed MatrixOP/MatrixMov or PIM MACs differ from frozen work")
    require(g["commands"] == rc["pimRingCommands"] == dc["pimDetailedCommands"] == w["commands"]
            and dc["pimKvPublications"] == w["publications"] and
            dc["pimKvVisibleBytes"] == w["kv_visible_bytes"] and
            0 < g["prefill_ovlp_ticks"] == rc["pimPrefillOverlapTicks"] <= ticks,
            "command, visibility or overlap mismatch")
    q = frozen["predictions"][policy][0]
    r = g["joint"]
    require(r["window"] == frozen["transfer"] == WINDOW and r["catalog"] == frozen["catalog"] and
            all(r[k] == q[k] for k in ("profile", "catalog", "policy", "fallback", "solo_kernel")) and
            r["count"] == len(q["options"]) and r["bound_layers"] == 4 and
            r["dispatched"] == q["selected"]["kernel"] and r["actual_mode"] == q["selected"]["mode"] == 1
            and all(isclose(r["selected"][k], v, rel_tol=1e-10) for k, v in q["selected"].items()),
            "guest did not execute frozen choice")
    require(0 < r["selector_ticks"] < r["decode_end_ticks"] <= ticks, "invalid selector/Decode clock")
    require(r["decode_end_ticks"] + 500 >= r["selector_ticks"] + g["decode_us"]*1e6,
            "Decode completion precedes worker service")
    layers = g["p_layers_us"]
    require(len(layers) == WINDOW["p_layers"]
            and all(start <= qkv <= attn <= end for start, qkv, attn, end in layers)
            and all(x[-1] <= y[0] for x, y in zip(layers, layers[1:]))
            and layers[0][0] + 0.0005 >= r["selector_ticks"]/1e6
            and layers[-1][-1] <= ticks/1e6 + 0.0005
            and abs(sum(e-b for b, _, _, e in layers)-g["prefill_us"]) < 0.005,
            "inconsistent Prefill layer timeline")
    # Both worker endpoints use the first guest clock read after WORKBEGIN.
    # The total ROI uses the outer m5 markers, including selector and join.
    p_end, d_end = layers[-1][-1], r["decode_end_ticks"]/1e6
    return dict(a, policy=policy, kernel=KERNELS[r["dispatched"]], mode=MODES[r["actual_mode"]],
                roi_us=ticks/1e6, decode_end_us=d_end, prefill_end_us=p_end,
                selector_us=r["selector_ticks"]/1e6, prefill_compute_us=g["prefill_us"],
                predicted_roi_us=q["selected"]["roi_us"], predicted_decode_us=q["selected"]["decode_us"],
                host_read_bytes=sum(ch["bytesRead::total"]), host_write_bytes=sum(ch["bytesWritten::total"]),
                max_quantum_ns=max(ch["pimMaxQuantumTicks"])/1000)


def collect(root):
    freeze = root/"freeze.json"
    frozen = read(freeze)
    require(digest(root/"qwen7b-tp-gem5") == frozen["driver"]["guest_sha256"]
            and digest(HERE/"PROTOCOL.md") == frozen["protocol_sha256"]
            and digest(HERE/"transfer.py") == frozen["script_sha256"], "freeze or binary drift")
    results = {p: one(root/p, p, frozen) for p in POLICY}
    launches = [read(root/p/"launch.json")["command"] for p in POLICY]
    require(launches[0][:2]+launches[0][3:-15] == launches[1][:2]+launches[1][3:-15]
            and len(" ".join(launches[0][-15:])) == len(" ".join(launches[1][-15:])),
            "mismatched binaries or argv")
    return compare(frozen, digest(freeze), results)


def compare(frozen, freeze_hash, results):
    """Compute the protocol endpoint without assuming the sign of the effect."""
    results = {p: summarize(frozen, p, results[p]) for p in POLICY}
    joint, seq = results["joint"], results["sequential"]
    for key in ("pimMacOps", "pimMatrixBytes"):
        require(joint["by_channel"][key] == seq["by_channel"][key], "channel work changed: " + key)
    for key in ("pimRankJobs", "pimBurstBytes", "pimKvVisibilityTicks", "pimReductionAdds"):
        require(joint["doorbell"][key] == seq["doorbell"][key], "PIM work changed: " + key)
    def saving(key):
        return 100*(seq[key]-joint[key])/seq[key]
    budget = WINDOW["budget_us"]
    met = not budget or joint["decode_end_us"] <= budget
    return dict(version=1, freeze_sha256=freeze_hash,
                matched_work=True, scope="fixed zero-weight O3 slice including selection",
                roi_reduction_pct=saving("roi_us"), decode_completion_reduction_pct=saving("decode_end_us"),
                predicted_us_saved=seq["predicted_roi_us"]-joint["predicted_roi_us"],
                net_us_saved=(seq["roi_ticks"]-joint["roi_ticks"])/1e6, budget_us=budget,
                transfer_improved=met and joint["roi_ticks"] < seq["roi_ticks"],
                budget_met=met if budget else None, measured=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    print(json.dumps(collect(ap.parse_args().root), indent=2, allow_nan=False))
