"""Read first-ROI DDR counters, retaining individual channels and binding to receipts."""
import argparse
import configparser
from pathlib import Path
import re

from p5_pair_audit import DDR, HERE, digest, read, require, save

COUNTERS = ("pimRefreshCount", "pimRefreshDeadlineMisses", "pimMaxRefreshDelayTicks",
            "pimMaxQuantumTicks", "pimOpsSubmitted", "pimChunksCompleted", "pimQuantaCompleted",
            "pimMacOps", "pimWaitHostTicks", "pimWaitRefreshTicks", "hostPktsBlockedByPim")


def sources(root=HERE):
    for r in read(root/"p5_7b_pairs.json"):
        b = 0 if r["mode"] == "prefill" else r["b"]
        # Q/K/V/O/FFN projections and two 129-row attention passes in each layer.
        macs = b*2*3584*(2*3584+2*512+3*18944+2*129)
        yield r["tag"], r["receipt_sha256"], macs, r["host_blk"], r["max_quantum_ns"]
    labels = {"serial": "ser", "cross": "crs", "adaptive": "adp"}
    for window, q in read(root/"p5_windows.json")["evidence"]["windows"].items():
        for policy, r in q["runs"].items():
            yield (f"{window}_1x4_k2_{labels[policy]}", r["receipt_sha256"],
                   r["pim_macs"], r["host_blk"], r["max_quantum_ns"])
    for split in ("train", "test"):
        for case in read(root/f"p5_depth28_{split}.json")["cases"]:
            for policy in ("serial", "cross"):
                r = case[policy]
                yield (f"{split}_k{case['k']}_b{case['batch']}_{policy}", r["receipt_sha256"],
                       r["pim_macs"], r["host_blocks"], r["max_quantum_ns"])


def extract(path):
    run = path.parent
    receipt = read(path)
    files = receipt["sha256"]
    stats = [f for f in files if Path(f).name == "stats.txt"]
    require(len(stats) == 1, "ambiguous stats path")
    prefix = Path(stats[0]).parent
    require(not prefix.is_absolute() and ".." not in prefix.parts, "invalid receipt path")
    for name in ("stats.txt", "summary.json", "config.ini"):
        key = (prefix/name).as_posix()
        require(digest(run/key) == files[key], "raw file changed")
    d = run/prefix
    raw = read(d/"summary.json")
    ticks = raw["roi_end_tick"]-raw["roi_begin_tick"]
    require(raw["roi_us"] == ticks/1e6 > 0 and raw["dram"] == "ddr5_4ch" and raw["pim_detail"],
            "unexpected ROI or DRAM")
    cfg = configparser.RawConfigParser()
    cfg.read(d/"config.ini")
    for i in range(4):
        section = cfg[f"board.memory.mem_ctrl{i}.dram"]
        require(all(section.getint(k) == v for k, v in DDR.items()), "different refresh geometry")
    text = (d/"stats.txt").read_text(errors="replace").split("---------- Begin Simulation Statistics ----------")
    require(len(text) > 1 and "---------- End Simulation Statistics" in text[1], "missing ROI")
    roi = text[1].split("---------- End Simulation Statistics", 1)[0]
    counters = {}
    for name in COUNTERS:
        items = sorted(re.findall(r"^board\.memory\.mem_ctrl(\d+)\.dram\."+name+r"\s+(\d+)\s", roi, re.M))
        require([i for i, _ in items] == list("0123"), "missing or duplicate channel")
        counters[name] = [int(v) for _, v in items]
    require(sum(counters["pimOpsSubmitted"]) == raw["detail_counters"]["pimRankJobs"]
            and sum(counters["pimWaitHostTicks"]) == raw["roi_metrics"]["pim_wait_host_ticks"],
            "inconsistent rank jobs or host wait")
    return dict(receipt_sha256=digest(path), ticks=ticks, **counters)


def check(data, root=HERE):
    rows = data["rows"]
    refs = list(sources(root))
    require(data["ddr"] == DDR and data["version"] == 1 and len(rows) == len(refs) == 45,
            "expected 11 two-layer, 18 window and 16 depth controls")
    deviations = []
    for tag, receipt, macs, blocks, quantum in refs:
        r = rows[tag]
        require(r["receipt_sha256"] == receipt and r["ticks"] > 0 and
                all(len(r[k]) == 4 and all(type(v) is int and v >= 0 for v in r[k]) for k in COUNTERS),
                "invalid channel or mismatched receipt")
        expected = DDR["ranks_per_channel"]*r["ticks"]/DDR["tREFI"]
        deviations.extend(abs(n-expected) for n in r["pimRefreshCount"])
        require(sum(r["pimRefreshDeadlineMisses"]) == 0 and
                max(r["pimMaxQuantumTicks"])/1000 == quantum and sum(r["pimMacOps"]) == macs
                and sum(r["hostPktsBlockedByPim"]) == blocks and r["pimOpsSubmitted"] == r["pimChunksCompleted"]
                and all(q >= n for q, n in zip(r["pimQuantaCompleted"], r["pimChunksCompleted"])),
                f"{tag} counter mismatch")
    require(max(deviations) <= 2*DDR["ranks_per_channel"], "refresh count outside ROI boundary tolerance")
    return dict(runs=len(rows), channel_observations=len(deviations), max_count_error=max(deviations),
                refresh_deadline_misses=0, max_delay_ns=max(max(r["pimMaxRefreshDelayTicks"])
                for r in rows.values())/1000, max_quantum_ns=max(max(r["pimMaxQuantumTicks"])
                for r in rows.values())/1000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipts", type=Path, nargs="+", help="raw benchmark roots with runs/ subdirectories")
    ap.add_argument("--archives", type=Path, default=HERE)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.receipts:
        receipts = {digest(p): p for root in args.receipts for p in root.glob("runs/*/receipt.json")}
        rows = {tag: extract(receipts[sha]) for tag, sha, *_ in sources(args.archives)}
        data = dict(version=1, ddr=DDR, rows=rows)
    else:
        data = read(args.archives/"p5_channels.json")
    print(check(data, args.archives))
    if args.out:
        save(args.out, data)
