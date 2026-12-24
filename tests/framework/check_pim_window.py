import os
#!/usr/bin/env python3
"""Exercise the gem5 operand window with a standalone sparse x86 guest."""

import argparse
import configparser
import json
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SE = ROOT / "sim/se_ace_pim.py"
GEM5 = ROOT.parent / "gem5/build/X86/gem5.fast"
MIB = 1 << 20
GIB = 1 << 30

# All writes use the actual mapped VA. Malformed device descriptors never
# dereference a guest address outside the mapping.
GUEST = r"""
#define _DEFAULT_SOURCE
#include "ace/Runtime/ace_addressed_pim.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static void reg(unsigned offset, uint64_t value) {
    __asm__ volatile ("sfence" ::: "memory");
    *(volatile uint64_t *)(ACE_DOORBELL_VA + offset) = value;
    __asm__ volatile ("mfence" ::: "memory");
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    const char mode = argv[1][0];
    const uintptr_t base = strtoull(argv[2], NULL, 10);
    const uint64_t limit = strtoull(argv[3], NULL, 10);
    const uint64_t k = mode == 'q' ? 3584 : 2;
    const uint64_t n = mode == 'q' ? 18944 : 32;
    const uint64_t matrix = limit - k * n * 2;
    const uint64_t y = mode == 'q' ? 16384 : 128;
    volatile uint16_t *x = (volatile uint16_t *)base;
    volatile uint16_t *w = (volatile uint16_t *)(base + matrix);
    volatile float *out = (volatile float *)(base + y);

    if (mode == 'h') {
        /* Grow the sparse guest heap across the old BAR and keep a live
         * value there while both runtime modules use the high BAR. */
        void *old = sbrk(0);
        if ((uintptr_t)old >= 0x80000000ULL || brk((void *)0x80001000ULL)) return 5;
        volatile uint64_t *sentinel = (volatile uint64_t *)0x80000000ULL;
        *sentinel = 0xabcde;
        ace_pim_device_t dev;
        ace_addressed_init_window(&dev, 12, 32, limit);
        ace_addressed_alloc(&dev, matrix - dev.used);
        uint16_t *weight = ace_addressed_alloc(&dev, 128);
        if ((uintptr_t)weight != (uintptr_t)w) return 6;
        uint16_t input[2] = {0x4040, 0x3f80};
        float result[32];
        weight[0] = 0x4000; weight[63] = 0xbf80;
        ace_m5_work_begin();
        ace_addressed_submit(&dev, 1, ACE_GEMV, input, weight, 2, 32, NULL, 0);
        ace_addressed_wait(&dev, result, 32);
        ace_m5_work_end();
        ace_addressed_destroy(&dev);
        if (result[0] != 6.0f || result[31] != -1.0f || *sentinel != 0xabcde ||
            brk(old)) return 7;
        printf("ACE_RUN_JSON {\"offset\":%" PRIu64 ",\"macs\":64}\n", matrix);
        return 0;
    }

    /* Fresh anonymous DRAM starts at zero. The last BF16 occupies the
     * final two mapped bytes. Resolve both input rows through the device. */
    if (mode != 's') {
        x[0] = 0x4040; x[k-1] = 0x3f80;
        w[0] = 0x4000; w[k*n-1] = 0xbf80;
    }
    ace_m5_work_begin();
    if (mode == 'p' || mode == 'v') {
        /* Each KV plane exceeds the old 64 MiB cap. Only two columns of
         * the first row are live. The panel interleaves pairs of rows. */
        uint64_t stride = 1048578, plane = 2 * stride * 32;
        uint64_t keys = limit - 2 * plane, values = limit - plane;
        volatile uint16_t *pk = (volatile uint16_t *)(base + keys);
        volatile uint16_t *pv = (volatile uint16_t *)(base + values);
        pk[0] = pv[0] = 0x4000; pk[2] = pv[2] = 0xbf80;
        reg(0x60, keys);
        reg(0x68, values + (mode == 'v' ? 2 : 0));
        reg(0x70, 1);
        reg(0x80, 1);
        reg(0x88, (32ULL << 32) | stride);
        reg(0x60, 0);
        reg(0x68, keys);
        reg(0x70, y);
        reg(0x78, 2);
        ace_pim_submit_async(1, 1, 2, 12, 3, 1, 0);
        ace_pim_wait_channels(12);
        if (out[0] != 5.0f) return 3;
        reg(0x68, values);
        reg(0x78, 3);
        ace_pim_submit_async(1, 2, 1, 12, 3, 1, 0);
        ace_pim_wait_channels(12);
        if (out[0] != 6.0f || out[1] != -3.0f) return 4;
        reg(0x98, 1);
    }
    if (mode != 's') {
        reg(0x60, 0);
        reg(0x68, matrix + (mode == 'b' ? 2 : 0));
        reg(0x70, mode == 'r' ? UINT64_MAX - 3 : y);
        reg(0x78, 1);
        reg(0x80, 2);
    }
    ace_pim_submit_async(1, n, k, 12, 3, 1, 0);
    ace_pim_wait_channels(12);
    ace_m5_work_end();
    if (mode == 'd') {
        ace_m5_work_begin();
        ace_m5_work_end();
    }
    if (mode != 's' && (*(volatile uint64_t *)(ACE_DOORBELL_VA + 0x90) != (mode == 'p' ? 3u : 1u) ||
        out[0] != 6.0f || out[n/2] != 0.0f || out[n-1] != -1.0f))
        return 2;
    printf("ACE_RUN_JSON {\"offset\":%" PRIu64 ",\"macs\":%" PRIu64 "}\n",
           matrix, k*n);
    return 0;
}
"""


def check(simulator, work):
    guests = {False: work / "legacy", True: work / "high"}
    for high, guest in guests.items():
        flags = ["-DACE_DOORBELL_VA=0x2000000000ULL"] if high else []
        subprocess.run([os.environ.get("ACE_X86_CC", "gcc"), "-std=c11", "-Wall", "-Wextra", "-Werror", "-static",
                        "-no-pie", "-O2", "-DACE_GEM5_DOORBELL", *flags, "-I", ROOT / "include",
                        ROOT / "runtime/ace_doorbell.c", ROOT / "runtime/ace_addressed_pim.c",
                        "-x", "c", "-", "-o", guest], input=GUEST, text=True, check=True)

    def run(name, mode="a", memory=2, window=64 * MIB, wide=True, high=False, error=None, extra=()):
        dest = work / name
        base = 0x1000000000 if wide else 0x50000000
        command = [simulator, "-d", dest, SE, "--mem-size", f"{memory}GiB"]
        if mode != "s":
            command.append("--addressed-pim")
        if wide:
            command.append("--wide-pim")
        if high:
            command.append("--wide-mmio")
        if window != 64 * MIB:
            command += ["--pim-window-bytes", str(window)]
        result = subprocess.run([*command, *extra, guests[high], mode, str(base), str(window)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=int(__import__("os").environ.get("ACE_GEM5_TIMEOUT", "600")))
        if error:
            if not result.returncode or error not in result.stdout:
                raise RuntimeError(f"{name}: expected {error}\n{result.stdout[-1500:]}")
        else:
            if result.returncode:
                raise RuntimeError(f"{name}: {result.stdout[-1500:]}")
            summary = json.loads((dest / "summary.json").read_text())
            config = configparser.ConfigParser(interpolation=None)
            config.read(dest / "config.ini")
            bell = config["board.cache_hierarchy.pim_doorbell"]
            values = {"pim_window_bytes": window, "pim_window_pa": memory * GIB // 2,
                      "pim_window_va": base, "doorbell_pa": memory * GIB,
                      "wide_mmio": high, "doorbell_va": 0x2000000000 if high else 0x80000000}
            if any(summary.get(key) != val for key, val in values.items()) or (
                int(bell["pim_window_bytes"]) != window or int(bell["pio_addr"]) != memory * GIB
            ):
                raise RuntimeError(f"{name}: wrong MMIO or operand mapping")
            roi = summary["roi_end_tick"] - summary["roi_begin_tick"]
            ticks = re.search(r"^simTicks\s+(\d+)", (dest / "stats.txt").read_text(), re.M)
            if not ticks or roi <= 0 or int(ticks[1]) != roi:
                raise RuntimeError(f"{name}: inconsistent ROI markers and statistics")
            metrics = summary["guest_metrics"]
            macs = 3584 * 18944 if mode == "q" else 64
            if metrics != dict(offset=window - 2 * macs, macs=macs):
                raise RuntimeError(f"{name}: incorrect guest result {metrics}")
            if mode != "s":
                # The 128-byte matrix touches one rank on each PIM channel.
                # The full projection spans both ranks on both PIM channels.
                # The KV test adds one rank job each for QK and PV.
                jobs = summary["roi_metrics"]["pim_ops_submitted"]
                if jobs != (4 if mode in ("q", "p") else 2):
                    raise RuntimeError(f"{name}: unexpected rank job count {jobs}")
        print(f"PASS {name}", flush=True)

    run("legacy-shape", "s", wide=False)
    run("legacy-addressed", wide=False)
    run("legacy-shared", wide=False, extra=("--placement", "shared_ddr"))
    run("one-page", window=4096)
    run("high-mmio-and-heap", "h", memory=8, window=4096, high=True)
    run("large-kv-and-high-offset", "p", memory=16, window=5 * GIB, high=True)
    run("qwen-gate", "q", memory=4, window=144 * MIB)
    run("max-dram", memory=64, window=32 * GIB, high=True)
    run("high-mmio-only", wide=False, high=True, error="--wide-mmio requires --wide-pim")
    run("duplicate-roi", "d", high=True, error="exactly one ordered WORKBEGIN/WORKEND pair")
    run("overrun-matrix", "b", window=4096, error="Invalid PIM operand range")
    run("wrapped-output", "r", window=4096, error="Invalid PIM operand range")
    run("overrun-kv", "v", window=144 * MIB, error="Invalid PIM operand range")
    run("unaligned", window=4097, error="positive multiple of 4096")
    run("empty", window=0, error="positive multiple of 4096")
    run("too-large", window=GIB + 4096, error="within half of DRAM")
    run("bar-overlap", window=GIB, wide=False, error="overlaps the MMIO doorbell")
    run("non-power-of-two", memory=3, error="power-of-two DRAM")
    run("below-range", memory=1, error="power-of-two DRAM")
    run("above-range", memory=128, error="power-of-two DRAM")
    run("unpartitioned", extra=("--placement", "shared_ddr"), error="require isolated_ch")
    run("asymmetric", extra=("--prefill-channels", "1"), error="shared or 2+2")
    run("non-addressed-wide", "s", error="require --addressed-pim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, default=GEM5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ace-window-") as tmp:
        check(args.simulator.resolve(), Path(tmp))


if __name__ == "__main__":
    main()
