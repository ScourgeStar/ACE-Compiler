"""Build and verify a short P6 deployment calibration with real O3 and SDE.

The fixture is deliberately small. It checks cadence provenance and equal work,
not 7B performance. Train first, lock K/B, then evaluate separate held-out prompts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path

from ace_compiler.cadence import fit_cadence, validate_cohort
from ace_compiler.deployment import validate_deployment
from ace_compiler.framework import build, digest, open_bundle, read, require, run, write
from ace_compiler.replay import replay
from ace_compiler.weights import normalize_config
from p4_provenance import experiment, fingerprint
from p5_cadence_audit import check_platform, match_events

HERE = Path(__file__).resolve().parent
CFG = normalize_config(dict(model_type="qwen2", model_name="P61-4L-H128-TP4",
    hidden_size=128, num_attention_heads=4, num_key_value_heads=4, head_dim=32,
    intermediate_size=256, num_hidden_layers=4, vocab_size=128, max_position_embeddings=256,
    tie_word_embeddings=False, rms_norm_eps=1e-6, rope_theta=10000.0, qkv_bias=True))
KS, BS = [2, 4], [1, 2]
PLATFORM = dict(cores=5, private_l2=True, dram="ddr5_4ch", memory_gib=2,
                pim_detail=True, quantum_divisor=8, cacheable_io=True)


def workload(split):
    specs = {"train": (13, [(3, 5), (6, 4), (15, 2)]),
             "test": (29, [(7, 6), (9, 4), (16, 1)])}
    seed, sizes = specs[split]
    return [dict(id=i, prompt=[(seed*j+7*i) % 128 for j in range(m)],
                 max_new_tokens=n, arrival_ns=0) for i, (m,n) in enumerate(sizes, 1)]


def design():
    result = dict(version=1, model_sha256=fingerprint(CFG), slots=3, capacity=16,
                  ttft_ns=5_000_000, tpot_ns=2_000_000, slice_layers=KS, batch_caps=BS)
    d, f, depth = CFG["hidden_size"], CFG["intermediate_size"], CFG["num_hidden_layers"]
    w = d*(4*d+3*f)
    for split in ("train", "test"):
        requests = workload(split)
        sizes = [(len(r["prompt"]), r["max_new_tokens"]) for r in requests]
        require(max(m+n-1 for m,n in sizes) == result["capacity"], "wrong KV length")
        total = sum(n for _,n in sizes)
        attn = sum(sum(range(m+1, m+n)) for m,n in sizes)
        raw = (json.dumps(requests, indent=2)+"\n").encode()
        result[split] = dict(workload_sha256=hashlib.sha256(raw).hexdigest(),
                             total_tokens=total, matrix_ops=depth*w*16*len(requests)//512,
                             pim_macs=depth*(w*(total-len(requests))+2*d*attn))
    return result


def measure(root, bundle, split, jobs):
    spec = design()
    depth = CFG["num_hidden_layers"]
    requests = workload(split)
    trace = root/f"{split}.json"
    write(trace, requests)
    plain = root/f"batch-{split}.json"
    write(plain, [{k:v for k,v in r.items() if k != "arrival_ns"} for r in requests])
    common = dict(slots=3, prefill_threads=4, decode_thread=True, memory_gib=2)
    functional = run(bundle, plain, root/f"sde-{split}", engine="sde", verify=True,
                     decode_batch=2, prefill_slice_layers=2, **common)
    tokens = [r["token_ids"] for r in functional["requests"]]
    meta = read(root/"provenance.json")
    require(functional["verified"] and digest(trace) == spec[split]["workload_sha256"],
            "failed SDE reference or workload identity")

    def case(key):
        k,b,mode = key
        out = root/"runs"/f"{split}-k{k}-b{b}-{mode}"
        rep = replay(bundle, trace, out, policy=mode, engine="gem5", decode_batch=b,
                     prefill_slice_layers=k, private_l2=True, num_cores=5, pim_detail=True,
                     pim_cacheable_io=True, pim_quantum_divisor=8, stable_argv=True, **common)
        folder = out/f"gem5-{mode}"
        sim = folder/"gem5"
        raw = read(sim/"summary.json")
        check_platform(sim, raw, k)
        mem, ex, dev, m = (rep[x] for x in ("memory", "execution", "device", "metrics"))
        require(rep["simulator_sha256"] == meta["tools"]["gem5.fast"] and mem["capacity"] == 16
                and m["completed"] == len(tokens) and tokens == [r["token_ids"] for r in rep["requests"]]
                and raw["roi_us"] == (raw["roi_end_tick"]-raw["roi_begin_tick"])/1e6 > 0,
                "O3 cohort differs from SDE or wrong ROI")
        good = 0
        for r in rep["requests"]:
            ts = r["token_ns"]
            if ts[0] <= spec["ttft_ns"] and ts[-1]-ts[0] <= spec["tpot_ns"]*(len(ts)-1):
                good += 1
        files = [out/"result.json", folder/"actual.bin", folder/"batch.bin",
                 sim/"config.ini", sim/"stats.txt", sim/"summary.json", sim/"guest.bin"]
        receipt = {str(p.relative_to(out)):digest(p) for p in files}
        write(out/"receipt.json", receipt)
        measured = dict(receipt_sha256=fingerprint(receipt), policy=mode, elapsed_ns=m["elapsed_ns"],
                        ttft_p99_ns=m["ttft_ns"]["p99"], tpot_p99_ns=m["tpot_ns"]["p99"],
                        itl_p99_ns=m["itl_ns"]["p99"], good_requests=good,
                        tokens_per_second=m["output_tokens_per_s"], paired_steps=ex["paired_steps"],
                        matrix_ops=dev["matrix_ops"], pim_macs=dev["pim_macs"], commands=ex["commands"],
                        dispatch_windows=ex["dispatch_windows"],
                        max_quantum_ns=max(ch["MaxQuantumTicks"] for ch in dev["channels"])/1000,
                        refresh_misses=sum(ch["RefreshDeadlineMisses"] for ch in dev["channels"]),
                        roi_ticks=raw["roi_end_tick"]-raw["roi_begin_tick"])
        print(split, key, m["elapsed_ns"], flush=True)
        return key, (measured, ex["timed_events"])

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = dict(pool.map(case, product(KS, BS, ("serial", "cross"))))
    cases = []
    for k,b in product(KS, BS):
        s, se = results[k,b,"serial"]
        c, ce = results[k,b,"cross"]
        samples, counts, shape = match_events(se, ce, requests, depth)
        cases.append(dict(k=k, batch=b, serial=s, cross=c, batch_histogram=counts,
                          speedup=s["elapsed_ns"]/c["elapsed_ns"], schedule_sha256=shape, samples=samples))
    data = dict(version=1, kind="matched_service_epochs", split=split,
                model_sha256=fingerprint(CFG), workload_sha256=digest(trace), summary_sha256=fingerprint(cases),
                provenance_sha256=digest(root/"provenance.json"), tools=meta["tools"],
                elf_sha256=digest(bundle/"ace-gem5"), weights_sha256=digest(bundle/"weights.bin"),
                revision=meta["revision"], dirty=meta["dirty"], tokens_sha256=fingerprint(tokens),
                total_tokens=sum(map(len,tokens)), reference=functional["reference"], hardware=PLATFORM,
                execution=dict(slots=3, placement="shared", grid="1x4", decode_thread=True,
                               max_seq=256, rows=64), cases=cases)
    validate_cohort(CFG, data, spec, split=split)
    return data


def lock(train):
    plan = fit_cadence(CFG, train, design())
    validate_deployment(CFG, plan)
    return dict(train_sha256=fingerprint(train), k=plan["prefill_slice_layers"],
                batch=plan["decode_batch"], policy=plan["runtime_policy"])


def check(folder):
    train, test, decision, spec, cfg = (read(folder/f"p61_{key}.json")
                                        for key in ("train", "test", "locked", "design", "config"))
    require(spec == design() and cfg == CFG and decision == lock(train), "P6 locked decision changed")
    for split, group in (("train",train), ("test",test)):
        validate_cohort(cfg, group, spec, split=split)
        require(group["summary_sha256"] == fingerprint(group["cases"]), "changed measured cases")
        selected = next(r for r in group["cases"] if
                        (r["k"], r["batch"]) == (decision["k"], decision["batch"]))
        print(split, decision, selected["speedup"], selected["cross"]["elapsed_ns"])
    require(all(train[k] == test[k] for k in ("tools","provenance_sha256","hardware","execution",
                "elf_sha256","weights_sha256")) and train["tokens_sha256"] != test["tokens_sha256"],
            "changed platform or duplicate tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--archive", type=Path, default=HERE)
    opt = parser.parse_args()
    if opt.measure:
        root = experiment(opt.measure, "p61", __file__, [HERE/"p5_cadence_audit.py",
                          HERE.parents[1]/"tests/framework/oracle.py"], fresh=True)
        print(root, flush=True)
        bundle = root/"bundle_shared_t4"
        write(root/"p61_config.json", CFG)
        write(root/"p61_design.json", design())
        build(root/"p61_config.json", None, bundle, placement="shared", fast_runtime=True,
              tail_tiles=True, tensor_parallel=4)
        open_bundle(bundle)
        train = measure(root, bundle, "train", opt.jobs)
        write(root/"p61_train.json", train)
        write(root/"p61_locked.json", lock(train))
        write(root/"p61_test.json", measure(root, bundle, "test", opt.jobs))
        check(root)
    else:
        check(opt.archive)
