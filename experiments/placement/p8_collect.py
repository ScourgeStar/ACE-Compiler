"""Audit captured O3 files without launching guests. Never score incomplete pairs."""
import argparse
from pathlib import Path

import p8_capture as cap
import p8_verify
from p8_capture import fx, b, require

WORK = ("matrix_ops", "commands", "macs", "kv_visible_bytes", "kv_publications",
        "pim_burst_bytes", "matrix_bytes", "multi_vec_ops", "coherence_ticks")


def equal_work(group):
    """Only the first two arms are isolated. Compare the three joint arms directly."""
    joint = [group[k] for k in ("serial", "basic", "aware") if k in group]
    for row in joint:
        for field in WORK:
            require(row[field] == joint[0][field], f"unequal joint work {field}")
            if "decode" in group and "prefill" in group:
                require(row[field] == group["decode"][field]+group["prefill"][field],
                        f"inconsistent isolated work {field}")


def collect(out, stage):
    f, bundle = fx.load(out)
    exp = bundle.parent
    provenance = b.read(exp/"provenance.json")
    tasks = [s for s in f["cases"] if s["stage"] == stage]
    require(tasks, "no cases for stage")
    rows, pending, failures, completed = [], [], [], {}
    for spec in tasks:
        name = spec["case"]
        group = {}
        for arm in fx.MODES:
            root = out/"runs"/name/arm
            done = []
            for path in sorted(root.glob("attempt-*")):
                if (path/"receipt.json").exists():
                    done.append(path)
                else:
                    failures.append(dict(case=name, arm=arm, attempt=path.name,
                                         state="failed" if (path/"failure.json").exists() else "unfinished"))
            require(len(done)<=1, f"repeated completion {root}")
            if not done:
                pending.append([name,arm])
                continue
            folder = done[0]
            record = cap.receipt(folder,cap.identity(out,f,spec,arm))
            start = b.read(folder/"start.json")
            require(start["inputs"]==record["inputs"] and all(record["host"][k]==start["host"][k]
                    for k in ("cpu","started_ns")), "capture start mismatch")
            row = p8_verify.verify(folder, spec, arm, f["cfg"], f["window"], f["mem_gib"])
            row.update(receipt_sha256=b.digest(folder/"receipt.json"), host=record["host"],
                       attempt=folder.name)
            rows.append(row)
            group[arm] = row
        equal_work(group)
        if group.keys()==fx.MODES.keys():
            t = {arm:r["roi_us"] for arm,r in group.items()}
            completed[name] = dict(roi_us=t, basic_minus_aware_us=t["basic"]-t["aware"],
                                   basic_minus_aware_pct=100*(t["basic"]-t["aware"])/t["basic"],
                                   serial_minus_basic_us=t["serial"]-t["basic"],
                                   serial_minus_aware_us=t["serial"]-t["aware"],
                                   gate_wait_us=group["aware"]["gate_wait_us"])
    data = dict(version=1, scope="Zero-projection body ROI. No output head, service or hardware claims.",
                profile=f["profile"], stage=stage, specs=tasks, config=f["cfg"],
                fixture_sha256=b.digest(out/"fixture.json"), elf_sha256=b.digest(bundle/fx.ELF),
                tools=provenance["tools"], mapping=cap.mapping(f),
                sources=dict(revision=provenance["revision"], dirty=provenance["dirty"],
                             source_sha256=b.cache.fingerprint(provenance["files"]),
                             driver_sha256=provenance["files"][fx.DRIVER.relative_to(b.ROOT).as_posix()]),
                acquisition_sha256=b.digest(Path(cap.__file__)),
                verifier_sha256=b.digest(Path(p8_verify.__file__)), rows=rows,
                pending=pending, other_attempts=failures, complete=not pending, comparisons=completed)
    if f["profile"]=="7b":
        report = fx.analysis.summarize(rows)
        data["analysis"] = {k:report[k] for k in ("cases","prediction_sha256_lf","scope",
                                                "controls","depth_checks","paired_checks")}
        data["analysis"]["targets"] = report["by_stage"][stage]
    return data


def compare(ref, new, *, compiler_change=False):
    """Keep a candidate result separate from the baseline and its predictions."""
    for field in ("version","profile","stage","specs","config","mapping",
                  "acquisition_sha256","verifier_sha256"):
        require(ref[field] == new[field], f"incompatible comparison {field}")
    changed = [k for k in sorted(set(ref["tools"]) | set(new["tools"]))
               if ref["tools"].get(k) != new["tools"].get(k)]
    require(not changed or (compiler_change and changed == ["ace-opt"]), "incompatible comparison tools")
    for report in (ref, new):
        require(report["complete"] and not report["pending"], "both campaigns must be complete")
    if ref["profile"] == "7b":
        require(ref["analysis"]["prediction_sha256_lf"]==new["analysis"]["prediction_sha256_lf"],
                "prediction set differs")
    def index(report):
        by_key = {(r["case"],r["arm"]):r for r in report["rows"]}
        specs = {s["case"]:s for s in report["specs"]}
        expected = {(name,arm) for name in specs for arm in fx.MODES}
        require(len(by_key)==len(report["rows"]) and set(by_key)==expected, "missing or duplicate arm")
        for (name, arm),row in by_key.items():
            work = p8_verify._work(specs[name],arm,report["config"])
            require(all(work[field] == row[field] for field in WORK) and
                    row["gate_enabled"] == int(arm=="aware" and specs[name]["gate"]) and
                    row["refresh_deadline_misses"]==0, "invalid archived comparator")
        return by_key
    before, after = index(ref), index(new)
    diffs = {}
    for key, r in before.items():
        candidate = after[key]
        require(all(candidate[k]==r[k] for k in WORK), f"different workload {key}")
        old, current = r["roi_us"], candidate["roi_us"]
        require(0 < old < float("inf") and 0 < current < float("inf"), "invalid duration")
        diffs.setdefault(key[0], {})[key[1]] = dict(baseline_us=old, candidate_us=current,
                saved_us=old-current, saved_pct=100*(old-current)/old,
                wait_change_us=candidate["gate_wait_us"]-r["gate_wait_us"])
    return dict(scope="Positive savings favor the candidate. One observation per arm.",
                baseline=ref["fixture_sha256"],candidate=new["fixture_sha256"],
                baseline_tools=ref["tools"], changed_tools=changed, cases=diffs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    ap.add_argument("--stage",required=True, choices=("smoke","A","B","C"))
    ap.add_argument("--partial",action="store_true",help="explicitly allow missing arms")
    ap.add_argument("--out",type=Path,help="write to a new JSON file")
    ap.add_argument("--check",type=Path,help="re-audit and compare an earlier report")
    ap.add_argument("--compiler-change",action="store_true",help="permit a changed ace-opt hash only")
    target = ap.add_mutually_exclusive_group()
    target.add_argument("--against",type=Path,help="re-audit baseline directory and compare two complete sets")
    target.add_argument("--baseline-report",type=Path,help="compare to a trusted archived report")
    args = ap.parse_args()
    report = collect(args.directory.resolve(),args.stage)
    print(f"{len(report['rows'])} verified, {len(report['pending'])} pending, "
          f"{len(report['other_attempts'])} unfinished or failed attempts")
    for key, result in report["comparisons"].items():
        print(f"{key:20s} basic minus aware {result['basic_minus_aware_us']:+11.3f} us"
              f" ({result['basic_minus_aware_pct']:+.3f}%)")
    if not report["complete"] and not args.partial:
        raise SystemExit("Incomplete. No report written. Use --partial for a progress snapshot.")
    if args.against or args.baseline_report:
        baseline = (collect(args.against.resolve(),args.stage) if args.against
                    else b.read(args.baseline_report))
        report["difference"] = compare(baseline,report,compiler_change=args.compiler_change)
        for name, changes in report["difference"]["cases"].items():
            print(name, "candidate savings", {k:round(v["saved_pct"],3) for k,v in changes.items()})
    if args.check:
        require(report==b.read(args.check), "archive differs from audited raw data")
    if args.out:
        fx.analysis.save_new(args.out, report)


if __name__ == "__main__":
    main()
