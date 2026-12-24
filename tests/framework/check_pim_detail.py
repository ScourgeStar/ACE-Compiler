import os
#!/usr/bin/env python3
"""Check patch 0014 against hand-counted DDR5 placements in gem5 X86 O3."""

import argparse
import configparser
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SE = ROOT / "sim/se_ace_pim.py"
GEM5 = ROOT.parent / "gem5/build/X86/gem5.fast"

GUEST = r"""
#include "ace/Runtime/ace_addressed_pim.h"
#include <inttypes.h>
#include <stdio.h>

enum { K = 16384, N = 32, MIB = 1 << 20 };
static uint16_t x[K];

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    ace_pim_device_t dev;
    ace_addressed_init(&dev, argv[1][0] == 's' ? 15 : 12, K);
    ace_addressed_alloc(&dev, MIB - dev.used);
    uint16_t *w = ace_addressed_alloc(&dev, K * N * sizeof(*w));
    ace_pim_cache_t kv = {.stride = 4, .width = 32};
    kv.k = ace_addressed_alloc(&dev, 4 * 32 * 2);
    kv.v = ace_addressed_alloc(&dev, 4 * 32 * 2);
    // Fresh SE memory is zero. The matrix occupies [1 MiB, 2 MiB).
    x[0] = 0x4040; x[1] = x[K-1] = 0x3f80;
    w[0] = 0x4000; w[N] = 0xbf80; w[K*N-1] = 0x4000;
    float out[N];
    ace_m5_work_begin();
    ace_addressed_submit(&dev, 1, ACE_GEMV, x, w, K, N, NULL, 0);
    ace_addressed_wait(&dev, out, N);
    uint64_t ready = ace_pim_get_done_tick();
    if (!ready || ready > ace_hw_cur_tick() || out[0] != 5 || out[N-1] != 2)
        return 2;
    for (unsigned i = 1; i < N-1; ++i)
        if (out[i] != 0) return 3;

    // The first two columns in a panel use a single burst per plane.
    kv.k[0] = kv.v[0] = 0x4000;
    kv.k[2] = kv.v[2] = 0xbf80;
    uint64_t before = ace_hw_cur_tick();
    ace_addressed_publish(&dev, &kv, 1, 1);
    uint64_t publish = ace_hw_cur_tick() - before;
    ace_addressed_submit(&dev, 1, ACE_QK, x, kv.k, 2, 1, &kv, 0);
    ace_addressed_wait(&dev, out, 1);
    if (out[0] != 5) return 4;
    kv.k[1] = kv.v[1] = 0x3f80;
    kv.k[3] = kv.v[3] = 0x4000;
    ace_addressed_publish(&dev, &kv, 1, 2);
    ace_addressed_submit(&dev, 1, ACE_PV, x, kv.v, 2, 2, &kv, 0);
    ace_addressed_wait(&dev, out, 2);
    if (out[0] != 7 || out[1] != -1 || dev.completed != 3) return 5;
    ace_addressed_release(&dev, &kv);
    ace_m5_work_end();
    ace_addressed_destroy(&dev);
    printf("ACE_RUN_JSON {\"ready\":%" PRIu64 ",\"publish\":%" PRIu64 "}\n",
           ready, publish);
    return 0;
}
"""


def expected(dram, jobs, all_banks, lanes, stage_ns, fence_ns):
    # One matrix row is one burst. With 64-byte striping, every output
    # has one contribution from each rank. Each of the 256 DRAM rows is
    # full. QK and PV each add one job, one row and one burst.
    waves = 256 // (32 if all_banks else 8) + 2
    setup = int(dram["tRP"]) + int(dram["tRCD"])
    rate = 64 / int(dram["tBURST"]) * float(dram["pim_internal_bw_mult"])
    transfer = jobs * int((1 << 20) / jobs / rate) + 2 * int(64 / rate)
    # Each level batches 32 independent outputs. Round each level up
    # separately, including the final underfilled stage.
    levels = [64, 32] if jobs == 4 else [128, 64, 32]
    stages = sum((adds + lanes - 1) // lanes for adds in levels)
    return dict(
        pimDetailedCommands=3, pimRankJobs=jobs + 2,
        pimBankTouches=jobs * 32 + 2, pimBgTouches=jobs * 8 + 2,
        pimRowActivations=256 + 2, pimRowWaves=waves,
        pimBurstBytes=(1 << 20) + 128,
        pimBankServiceTicks=transfer + waves * setup,
        pimPartialOutputs=jobs * 32 + 3, pimReductionAdds=sum(levels),
        pimReductionTicks=stages * stage_ns * 1000,
        pimKvPublications=2, pimKvVisibleBytes=2 * 32 * 4,
        pimKvVisibilityTicks=2 * fence_ns * 1000,
    )


def check(simulator, work):
    guest = work / "detail"
    subprocess.run([os.environ.get("ACE_X86_CC", "gcc"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-static", "-no-pie", "-DACE_GEM5_DOORBELL", "-I", ROOT / "include",
                    ROOT / "runtime/ace_doorbell.c", ROOT / "runtime/ace_addressed_pim.c",
                    "-x", "c", "-", "-o", guest], input=GUEST, text=True, check=True)

    def run(name, *, shared=False, detail=True, addressed=True,
            granularity="rank", lanes=16, stage=1, fence=20, error=None):
        dest = work / name
        placement = "shared_ddr" if shared else "isolated_ch"
        cmd = [simulator, "-d", dest, SE, "--placement", placement,
               "--pim-granularity", granularity]
        if addressed:
            cmd.append("--addressed-pim")
        if detail:
            cmd.append("--pim-detail")
        if lanes != 16:
            cmd.append(f"--pim-reduction-lanes={lanes}")
        if stage != 1:
            cmd.append(f"--pim-reduction-stage={stage}ns")
        if fence != 20:
            cmd.append(f"--pim-kv-fence={fence}ns")
        result = subprocess.run([*cmd, guest, placement], timeout=int(__import__("os").environ.get("ACE_GEM5_TIMEOUT", "600")),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if error:
            if not result.returncode or error not in result.stdout:
                raise RuntimeError(f"{name}: expected {error}\n{result.stdout[-1500:]}")
            print(f"PASS {name}", flush=True)
            return
        if result.returncode:
            raise RuntimeError(f"{name}: {result.stdout[-1500:]}")
        summary = json.loads((dest / "summary.json").read_text())
        config = configparser.ConfigParser(interpolation=None)
        config.read(dest / "config.ini")
        jobs = 8 if shared else 4
        counters = expected(config["board.memory.mem_ctrl2.dram"], jobs,
                            granularity == "all_bank", lanes, stage, fence) if detail else {}
        params = dict(pim_detail=True, pim_reduction_lanes=lanes,
                      pim_reduction_stage=f"{stage}ns", pim_kv_fence=f"{fence}ns") if detail else {}
        if summary["pim_detail"] != detail or summary["detail_parameters"] != params:
            raise RuntimeError(f"{name}: unexpected parameters {summary['detail_parameters']}")
        if summary["roi_metrics"]["pim_ops_submitted"] != jobs + 2:
            raise RuntimeError(f"{name}: rank jobs disagree with DRAM statistics")
        actual = summary["detail_counters"]
        if counters != actual:
            diff = {k: (counters.get(k), actual.get(k)) for k in counters.keys() | actual.keys()
                    if counters.get(k) != actual.get(k)}
            raise RuntimeError(f"{name}: counter differences (expected, actual) {diff}")
        timing = summary["guest_metrics"]
        if not summary["roi_begin_tick"] < timing["ready"] < summary["roi_end_tick"]:
            raise RuntimeError(f"{name}: invalid GEMV completion tick")
        print(f"PASS {name}", flush=True)
        return timing

    run("legacy", detail=False)
    baseline = run("defaults")
    run("all-bank", granularity="all_bank")
    run("shared-eight-ranks", shared=True, granularity="bank_group")
    slow = run("narrow-reduction", lanes=7, stage=1000)
    # Same command stream until the first reduction. Compare actual MMIO
    # completion timestamps so counters alone cannot satisfy the test.
    if slow["ready"] - baseline["ready"] != 15 * 1_000_000 - 6 * 1000:
        raise RuntimeError("unexpected change in GEMV completion time")
    zero = run("zero-fence", fence=0)
    delayed = run("long-fence", fence=1000)
    if delayed["publish"] - zero["publish"] < 1_000_000:
        raise RuntimeError("KV acknowledgement did not wait for the extra fence")
    run("shape-only", addressed=False, error="--pim-detail requires --addressed-pim")
    run("zero-lanes", lanes=0, error="positive 32-bit integer")
    run("zero-stage", stage=0, error="at least 1ps")
    run("negative-fence", fence=-1, error="fence must be nonnegative")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, default=GEM5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ace-pim-detail-") as tmp:
        check(args.simulator.resolve(), Path(tmp))


if __name__ == "__main__":
    main()
