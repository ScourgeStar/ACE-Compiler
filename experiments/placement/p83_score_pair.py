"""Adjudicate exactly the registered B/C moderate K4 body pair. Never launches gem5."""
import argparse
import json
import math
from pathlib import Path

from p8_collect import WORK, collect
from p8_fixture import b, require

LIMIT_MS = 106.0
EXPECTED_PLAN = {
    "B": "09872d8277fc841d950a46d974981e5c79b6240b6c6d115150d821b7b6ef6dd6",
    "C": "877162871447728670cbd858f212d3443477ac89f474dd3a25abcda82f36de7a",
}


def decide(before, after):
    """Only compare a common K4 action. Never infer feasibility of K2 or a service SLO."""
    require(all(before[k] == after[k] for k in WORK), "unequal work")
    results = {}
    for name, r in (("B",before),("C",after)):
        require((r["case"],r["arm"],r["gate_enabled"],r["refresh_deadline_misses"])
                == ("moderate","aware",1,0), "wrong window, gate or refresh")
        require(math.isfinite(r["roi_us"]) and r["roi_us"] > 0, "invalid duration")
        rd, wr = r["dram_read_bytes"], r["dram_write_bytes"]
        require(len(rd) == len(wr) == 4 and all(math.isfinite(x) and x >= 0 for x in rd+wr),
                "four nonnegative read and write counters required")
        results[name] = dict(body_ms=r["roi_us"]/1000, within_budget=r["roi_us"]<=LIMIT_MS*1000,
                             prefill_ms=r["prefill_us"]/1000, decode_ms=r["decode_us"]/1000,
                             gate_wait_ms=r["gate_wait_us"]/1000, row_conf=r["row_conf"],
                             host_dram_read_mib=sum(rd)/(1<<20), host_dram_write_mib=sum(wr)/(1<<20),
                             receipt=r["receipt_sha256"])
    old, new = results.values()
    transition = {(False,True):"only_C", (True,False):"only_B",
                  (True,True):"both", (False,False):"neither"}
    return dict(scope="P8.3 moderate, 4P28D aware, fixed K4. Aggregate host DDR includes both sides. "
                      "No K2 label, service TPOT, or isolated Prefill attributed to this measurement.",
                body_budget_ms=LIMIT_MS, observations=results,
                within_budget=transition[old["within_budget"],new["within_budget"]],
                B_minus_C_ms=old["body_ms"]-new["body_ms"],
                B_minus_C_host_mib=sum(old[k]-new[k] for k in ("host_dram_read_mib","host_dram_write_mib")))


def adjudicate(root):
    pair = b.read(root/"pair.json")["plans"]
    reports, rows = [], []
    for name, nb in (("B",0),("C",256)):
        r = collect(root/name,"A")
        p = pair[name]
        require(p["n_block"] == nb and p["profile_sha256"] == EXPECTED_PLAN[name]
                and p["fixture"] == r["fixture_sha256"] and p["timing_guest"] == r["elf_sha256"],
                "receipt is not the registered P8.3 build")
        f = b.read(root/name/"fixture.json")
        bundle = root/name/f["exp"]/"bundle_shared_t4_f8"
        plan = b.read(bundle/"plan.json")
        require(plan["tensor_n_block"] == nb and plan["stage_profile"]["profile_sha256"] == EXPECTED_PLAN[name]
                and all(b.digest(bundle/k) == v for k,v in p["artifacts"].items()), "artifact changed")
        matches = [x for x in r["rows"] if (x["case"],x["arm"]) == ("moderate","aware")]
        require(len(matches)==1, f"{name} requires one successful moderate/aware receipt")
        reports.append(r)
        rows.append(matches[0])
    for k in ("specs","sources","tools","mapping","config","acquisition_sha256","verifier_sha256"):
        require(reports[0][k] == reports[1][k], "incompatible "+k)
    require(pair["B"]["timing_guest"] != pair["C"]["timing_guest"], "same guest twice")
    return decide(*rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    print(json.dumps(adjudicate(args.pair.resolve()),indent=2,allow_nan=False))
