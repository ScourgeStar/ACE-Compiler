"""Export unsliced, single-batch 2L gem5 pairs for ace_compiler recommend.

This accepts the retained P4 archives and fresh benchmark directories with
receipts. The projected 28-layer system and a multi-round pair both describe
different work, so neither can train a two-layer deployment.
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_p4_7b_tp as bench
from ace_compiler.deployment import _validated_profile
from ace_compiler.framework import digest, read, write
from ace_compiler.placement import plan_placement
from ace_compiler.weights import normalize_config


ARCHIVES = {
    "293f04812b15c1129ca897117eca3669de3f17db011b59cbce62af8a77a0c9e8": "P4 baseline",
    "b18c77d65ac8e4735aa2e2e76cadff5a94adfd7bfb92662d37ec9b9757871ebb": "P4 opt",
}


def _verify_run(folder, row, cfg):
    """Check the retained runtime files before accepting current-build timings."""
    if not row["tag"] or Path(row["tag"]).name != row["tag"] or row["tag"] in (".", ".."):
        raise ValueError("invalid run tag")
    bundle = folder / f"bundle_{row['bundle']}"
    run = folder / "runs" / row["tag"]
    args = [str(row[k]) for k in ("mode", "m", "b", "s_kv", "pos_offset", "prefill_threads",
                                   "decode_thread", "attn_order", "dec_batches")]
    args.append(str(bench.WIN_BYTES))
    inputs = dict(bundle=digest(bundle / "receipt.json"), elf=digest(bundle / "qwen7b-tp-gem5"),
                  guest_args=args, placement=row["placement"], cores=row["num_cores"])
    raw = read(run / "summary.json")
    if (read(bundle / "config.json") != cfg or inputs["elf"] != row.get("elf_sha256")
            or digest(run / "receipt.json") != row.get("receipt_sha256")
            or read(bundle / "receipt.json")["inputs"]["provenance"] != digest(folder / "provenance.json")
            or not bench.cache.reuse(run, inputs, ["summary.json", "stats.txt", "guest.bin", "config.ini"])
            or raw["guest_args"] != args or raw["dram"] != "ddr5_4ch" or not raw["private_l2"]
            or raw["num_cores"] != row["num_cores"] or not raw["pim_cacheable_io"]
            or not raw["pim_detail"] or raw["pim_quantum_divisor"] != 8
            or raw["placement"] != ("shared_ddr" if row["placement"] == "shared" else "isolated_ch")
            or raw["roi_us"] != (raw["roi_end_tick"] - raw["roi_begin_tick"])/1e6
            or raw["roi_us"] != row["roi_2l_us"] or row["refresh_deadline_misses"]):
        raise ValueError(f"unverified P4 source {row['tag']}")


def convert(path, config=None):
    rows = read(path)
    if not isinstance(rows, list):
        raise ValueError("expected 2L gem5 timing rows, analytical projections are ineligible")
    fingerprint = digest(path)
    source = dict(timings_sha256=fingerprint, kind="gem5_2l_timing_only", dram="ddr5_4ch",
                  kv_definition="s_kv + 1, including current input", layers=2)
    expected = dict(bench.QWEN7B_2L_CFG)
    if fingerprint in ARCHIVES:
        source.update(archive=ARCHIVES[fingerprint], revision="85b1761")
    else:
        metadata = path.parent / "provenance.json"
        if not metadata.is_file() or read(metadata).get("runner") != "bench_p4_7b_tp.py":
            raise ValueError("unrecognized archive or missing P4 driver provenance")
        if path.parent.name == "long":
            expected["max_position_embeddings"] = 8192
        source.update(provenance_sha256=digest(metadata), tools=read(metadata)["tools"])
    cfg = normalize_config(expected)
    if config is not None and normalize_config(config) != cfg:
        raise ValueError("only the matching two-layer benchmark config is eligible")
    pairs = {}
    for row in rows:
        if row["mode"] not in ("serial", "cross") or row["dec_batches"] != 1:
            continue
        spec = dict(bench.BUNDLES).get(row["bundle"])
        workers = row["prefill_threads"]
        if (not spec or row["placement"] != spec["placement"] or row["tp"] != spec["tensor_parallel"]
                or workers not in (4, 8) or row["num_cores"] != workers+1 or row["tp"] != 4
                or row["grid"] != f"{workers//4}x4" or row["decode_thread"] != 1 or row["pos_offset"] != 0
                or row["attn_order"] != "fused" or row["m"] not in (16, 32, 64)):
            raise ValueError("expected a 4P+1D or 8P+1D unsliced 2L TP4 pair at Prefill pos=0")
        if fingerprint not in ARCHIVES:
            _verify_run(path.parent, row, cfg)
        key = row["bundle"], row["grid"], row["m"], row["b"], row["s_kv"]
        pair = pairs.setdefault(key, {})
        if row["mode"] in pair:
            raise ValueError(f"duplicate {row['mode']} observation for {key}")
        pair[row["mode"]] = row
    if not pairs:
        raise ValueError("no single-batch serial/cross pairs")
    points = []
    for (name, grid, m, b, s), pair in sorted(pairs.items()):
        if set(pair) != {"serial", "cross"}:
            raise ValueError(f"missing control for {name}")
        serial, cross = pair["serial"], pair["cross"]
        if serial.get("elf_sha256") != cross.get("elf_sha256"):
            raise ValueError("serial and cross used different executables")
        spec = dict(bench.BUNDLES)[name]
        plan = plan_placement(cfg, spec["placement"], group_size=spec.get("group_size", 1))
        points.append(dict(grid=grid, k=0, batch=b, rows=m, kv=s+1,
                           serial_ms=serial["roi_2l_us"]/1000, cross_ms=cross["roi_2l_us"]/1000,
                           private_l2=True, decode_thread=True, placement=plan["policy"],
                           group_size=plan.get("group_size", 1), replica_bytes=plan["replica_bytes"],
                           source_tags=[serial["tag"], cross["tag"]]))
    profile = dict(version=1, model_sha256=bench.cache.fingerprint(cfg), source=source, points=points)
    _validated_profile(cfg, profile)
    return cfg, profile


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timings", type=Path, default=HERE / "p4_7b_tp_opt.json")
    ap.add_argument("--config", type=Path, help="optional assertion of the two-layer input model")
    ap.add_argument("--out", type=Path, required=True, help="new directory for config.json and profile.json")
    args = ap.parse_args(argv)
    try:
        cfg, profile = convert(args.timings, read(args.config) if args.config else None)
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "config.json", cfg)
        write(args.out / "profile.json", profile)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.error(str(exc))
    print(f"Wrote {len(profile['points'])} paired observations to {args.out}")


if __name__ == "__main__":
    main()
