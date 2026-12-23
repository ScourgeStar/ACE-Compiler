"""Train a two-grid profile using the second epoch of two simultaneous requests.

The first epoch warms the model with 16 rows. The second decodes one more
token for request 1 and prefills 64 rows for request 2. Both requests end
after this epoch, including the CPU vocabulary projection. This is a small
synthetic functional and scheduling fixture, not a Qwen-7B projection.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import configparser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.deployment import recommend
from ace_compiler.framework import build, digest, read, require, run, write
from ace_compiler.replay import replay
from ace_compiler.weights import normalize_config
import p4_provenance as cache

MODEL = dict(model_type="qwen2", model_name="Grid2-H128-MHA-TP4", hidden_size=128,
             num_attention_heads=4, num_key_value_heads=4, head_dim=32,
             intermediate_size=256, num_hidden_layers=2, vocab_size=64,
             max_position_embeddings=128, tie_word_embeddings=True,
             rms_norm_eps=1e-6, rope_theta=1e6, qkv_bias=True)
REQUESTS = [dict(id=i, prompt=[(7*j+i) % 64 for j in range(m)], max_new_tokens=n)
            for i, m, n in ((1, 16, 2), (2, 64, 1))]
TRACE = [dict(r, arrival_ns=0) for r in REQUESTS]
RUNTIME = dict(slots=2, decode_batch=1, prefill_threads=8, decode_thread=True, memory_gib=2)
SIM = dict(private_l2=True, num_cores=9, pim_cacheable_io=True, pim_detail=True,
           pim_quantum_divisor=8, stable_argv=True)
SEARCH = dict(slots_required=2, cores=9, mem_gib=2, max_seq=64, rows=64,
              kv=17, decode_batch=1, hybrid=True, measured_only=True)


def prepare(root, ftp):
    bundle = root / f"ffn{ftp}"
    build(root/"config.json", None, bundle, fast_runtime=True, placement="shared",
          tensor_parallel=4, ffn_tensor_parallel=ftp)
    report = run(bundle, root/"requests.json", root/f"verify{ftp}", engine="sde",
                 policy="cross", verify=True, **RUNTIME)
    require(report["verified"] and report["reference"]["greedy_match"], "functional preflight failed")
    print("SDE verified", ftp, flush=True)


def receipt_files(mode):
    return ["result.json", "requests.json"] + [f"gem5-{mode}/{name}" for name in (
        "actual.bin", "batch.bin", "gem5/stats.txt", "gem5/config.ini", "gem5/summary.json")]


def measure(root, ftp, mode):
    out = root / f"ffn{ftp}_{mode}"
    report = replay(root/f"ffn{ftp}", root/"trace.json", out, engine="gem5",
                    policy=mode, **RUNTIME, **SIM)
    cache.finish(out, dict(provenance=digest(root/"provenance.json"),
                           bundle=report["bundle_sha256"]), receipt_files(mode))
    print("O3 complete", ftp, mode, flush=True)


def profile(root):
    cfg = normalize_config(MODEL)
    require(read(root/"config.json") == MODEL and read(root/"requests.json") == REQUESTS
            and read(root/"trace.json") == TRACE, "unexpected grid fixture")
    provenance = read(root/"provenance.json")
    ddr = dict(ranks_per_channel=2, banks_per_rank=32, bank_groups_per_rank=8,
               tREFI=3900000, tRFC=295000, pim_quantum_divisor=8, pim_host_turn_window=0)
    source = dict(kind="gem5_grid_epoch", precision="BF16 FP32 accumulate", weights="synthetic", ddr=ddr,
                  tools=provenance["tools"], revision=provenance["revision"], dirty=provenance["dirty"],
                  provenance_sha256=digest(root/"provenance.json"), trace_sha256=digest(root/"trace.json"),
                  hardware=dict(dram="ddr5_4ch", **RUNTIME, **SIM), grids=[])
    points = []
    common = {}
    for ftp in (4, 8):
        bundle = root/f"ffn{ftp}"
        reference = read(root/f"verify{ftp}"/"result.json")
        manifest = read(bundle/"manifest.json")
        require(reference["verified"] and reference["reference"]["greedy_match"]
                and reference["bundle_sha256"] == digest(bundle/"manifest.json")
                and manifest["source"] == "synthetic" and manifest["tensor_parallel"] == 4
                and manifest.get("ffn_tensor_parallel", 4) == ftp, "invalid grid reference")
        require(all(digest(bundle/name) == manifest["sha256"][name]
                    for name in ("ace-gem5", "ace-sde", "weights.bin", "plan.json")),
                "changed grid guest or inputs")
        tokens = [r["token_ids"] for r in reference["requests"]]
        entry = dict(ffn_tensor_parallel=ftp, reference=reference["reference"],
                     sde_sha256=digest(bundle/"ace-sde"),
                     elf_sha256=digest(bundle/"ace-gem5"), weights_sha256=digest(bundle/"weights.bin"))
        source["grids"].append(entry)
        point = dict(grid="2x4", ffn_tensor_parallel=ftp, placement="shared", decode_thread=True,
                     group_size=1, rows=64, k=0, kv=17, batch=1, private_l2=True, replica_bytes=0)
        points.append(point)
        for mode in ("serial", "cross"):
            folder = root/f"ffn{ftp}_{mode}"
            require(cache.reuse(folder, dict(provenance=source["provenance_sha256"],
                          bundle=reference["bundle_sha256"]), receipt_files(mode)), "no O3 receipt")
            result = read(folder/"result.json")
            gem5 = folder/f"gem5-{mode}"/"gem5"
            summary = read(gem5/"summary.json")
            settings = configparser.ConfigParser(interpolation=None)
            settings.read(gem5/"config.ini")
            for i in range(4):
                ch = settings[f"board.memory.mem_ctrl{i}.dram"]
                require(all(ch.getint(k) == v for k, v in ddr.items()) and
                        not ch.getboolean("pim_rank_stagger") and not ch.getboolean("pim_dual_row_buffer"),
                        "unexpected DRAM controller")
            execution, device, layout = (result[k] for k in ("execution", "device", "memory"))
            events = execution["timed_events"]
            require(result["simulator_sha256"] == source["tools"]["gem5.fast"]
                    and result["bundle_sha256"] == reference["bundle_sha256"]
                    and result["policy"] == mode and result["engine"] == "gem5"
                    and summary["dram"] == "ddr5_4ch" and summary["placement"] == "shared_ddr"
                    and all(layout.get(k) == v for k, v in {**RUNTIME, **SIM}.items())
                    and [r["token_ids"] for r in result["requests"]] == tokens
                    and execution["paired_steps"] == int(mode == "cross")
                    and len(events) == 2 and events[0]["prefill"] == 1 and not events[0]["decodes"]
                    and (events[1]["prefill"], events[1]["decodes"], events[1]["chunk"]) == (2, [1], 64),
                    "grid measurement failed equal-work audit")
            work = dict(weights_sha256=entry["weights_sha256"], tokens=tokens,
                        matrix_ops=device["matrix_ops"], pim_macs=device["pim_macs"],
                        commands=execution["commands"], publications=execution["publications"])
            if not common:
                common = work
            require(work == common, "changed work or greedy tokens across grids")
            point[f"{mode}_ms"] = (events[1]["end_ns"] - events[1]["start_ns"]) / 1e6
            entry[mode] = dict(epoch=events[1], roi_begin_tick=device["roi_begin_tick"],
                               roi_end_tick=device["roi_end_tick"],
                               receipt_sha256=digest(folder/"receipt.json"),
                               refresh_misses=sum(ch["RefreshDeadlineMisses"] for ch in device["channels"]),
                               max_quantum_ns=max(ch["MaxQuantumTicks"] for ch in device["channels"]) / 1000,
                               kv_visibility_ticks=device["detail_counters"]["pimKvVisibilityTicks"],
                               row_conflicts=summary["roi_metrics"]["pim_row_conflicts_caused"],
                               host_blocked=summary["roi_metrics"]["host_pkts_blocked_by_pim"],
                               matrix_ops_per_core=device["matrix_ops_per_core"])
    source["work"] = common
    data = dict(version=1, model_sha256=cache.fingerprint(cfg), source=source, points=points)
    selected = recommend(cfg, **SEARCH, profile=data)
    require(len(selected["candidates"]) == 2, "expected two calibrated grids")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4))
    parser.add_argument("--audit", action="store_true", help="audit an existing experiment directory")
    args = parser.parse_args()
    if args.audit:
        root = args.out
    else:
        root = cache.experiment(args.out, "p6_grid", __file__, [
            ROOT / "tests"/f for f in ("framework/oracle.py", "framework/oracle_hybrid.py",
                                        "cross_request/oracle.py")], fresh=True)
        print(root, flush=True)
        for name, data in (("config", MODEL), ("requests", REQUESTS), ("trace", TRACE)):
            write(root/f"{name}.json", data)
        # Avoid concurrent SDE/Pin processes when validating nine-thread guests.
        for ftp in (4, 8):
            prepare(root, ftp)
        with ThreadPoolExecutor(args.jobs) as pool:
            cases = [(ftp, mode) for ftp in (4, 8) for mode in ("serial", "cross")]
            list(pool.map(lambda args: measure(root, *args), cases))
    data = profile(root)
    if not args.audit:
        write(root/"profile.json", data)
    require(data == read(root/"profile.json"), "profile content mismatch")
    print(data["points"], flush=True)


if __name__ == "__main__":
    main()
