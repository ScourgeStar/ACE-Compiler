import os
"""Check shared BF16 panels and physically separated layers with gem5 patch 0015."""
import argparse
import configparser
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"python"))
from ace_compiler.framework import SE, require

GIB = 1 << 30
GUEST = r"""
#include "ace/Runtime/ace_addressed_pim.h"
#include <stdio.h>
#include <stdlib.h>

static void reg(unsigned off, uint64_t val) {
    __asm__ volatile ("sfence" ::: "memory");
    *(volatile uint64_t *)(ACE_DOORBELL_VA + off) = val;
    __asm__ volatile ("mfence" ::: "memory");
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char variant = argv[1][0];
    const size_t size = strtoull(argv[2], NULL, 10);
    const uintptr_t va = 0x1000000000ULL;
    volatile uint16_t *x = (volatile uint16_t *)va;
    volatile float *y = (volatile float *)(va+64);
    if (variant == 'q') {
        /* Full Qwen2.5-7B Gate shape. Initialize a sparse pattern including
         * the final BF16 element and a nontrivial inner panel. */
        const unsigned k = 3584, n = 18944;
        const size_t off = size - (size_t)k*n*2;
        volatile uint16_t *w = (volatile uint16_t *)(va+off);
        volatile float *out = (volatile float *)(va+8192);
        x[2] = 0x4000;
        x[k-1] = 0xbf80;
        w[ace_panel32_index(k,2,193)] = 0x4040;
        w[(size_t)k*n-1] = 0x4080;
        ace_m5_work_begin();
        reg(0x60,0); reg(0x68,off); reg(0x70,8192);
        reg(0x78,4); reg(0x80,1);
        ace_pim_submit_async(1,n,k,12,3,1,0);
        ace_pim_wait_channels(12);
        ace_m5_work_end();
        if (out[0] || out[193] != 6.0f || out[n-1] != -4.0f) return 4;
        puts("ACE_RUN_JSON {\"panels\":1}");
        return 0;
    }
    x[0] = 0x4000;
    x[3] = 0xbf80;
    ace_m5_work_begin();
    for (int group=0; group<2; ++group) {
        size_t off = group ? size-512 : 4096;
        volatile uint16_t *w = (volatile uint16_t *)(va+off);
        const volatile uint16_t *ro = (const volatile uint16_t *)(0x3000000000ULL+off);
        w[ace_panel32_index(4,0,1)] = 0x4040;
        w[ace_panel32_index(4,3,32)] = 0x4080;
        w[255] = 0x3f80;
        __asm__ volatile ("mfence" ::: "memory");
        if (ro[2] != 0x4040 || ro[255] != 0x3f80) return 2;
        reg(0x60,0);
        reg(0x68,off);
        reg(0x70,64);
        reg(0x78,4);
        reg(0x80,group+1);
        unsigned mask = group || variant == 'm' ? 12 : 3;
        ace_pim_submit_async(1,64,variant=='k'?3:4,mask,3,1,0);
        ace_pim_wait_channels(mask);
        if (y[1] != 6.0f || y[32] != -4.0f || y[63] != -1.0f) return 3;
    }
    ace_m5_work_end();
    puts("ACE_RUN_JSON {\"panels\":2}");
    return 0;
}
"""


def check(sim, out):
    guest = out/"guest"
    subprocess.run([os.environ.get("ACE_X86_CC", "gcc"), "-O2", "-std=c11", "-static", "-no-pie", "-I", ROOT/"include",
                    "-DACE_GEM5_DOORBELL", "-DACE_DOORBELL_VA=0x2000000000ULL",
                    ROOT/"runtime/ace_doorbell.c", "-x", "c", "-", "-o", guest],
                   text=True, input=GUEST, check=True)

    def run(name, variant="a", gib=2, size=8*4096, shift=0, error=None):
        d = out/name
        base = (gib*GIB-size)//2 + shift
        proc = subprocess.run([sim, "-d", d, SE, "--dram", "ddr5_4ch", "--placement", "isolated_ch",
                               "--addressed-pim", "--wide-pim", "--wide-mmio", "--pim-detail",
                               "--mem-size", f"{gib}GiB", "--pim-window-base", str(base),
                               "--pim-window-bytes", str(size), guest, variant, str(size)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=int(__import__("os").environ.get("ACE_GEM5_TIMEOUT", "600")))
        if error:
            require(proc.returncode and error in proc.stdout, proc.stdout[-900:])
        else:
            require(proc.returncode == 0, proc.stdout[-900:])
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read(d/"config.ini")
            summary = json.loads((d/"summary.json").read_text())
            count = 1 if variant == "q" else 2
            byte_count = 3584*18944*2 if variant == "q" else 1024
            require(summary["guest_metrics"] == {"panels": count}
                    and summary["detail_counters"]["pimDetailedCommands"] == count
                    and summary["detail_counters"]["pimBurstBytes"] == byte_count
                    and int(cfg["board.workload"]["reserved_start"]) == base == summary["pim_window_pa"]
                    and int(cfg["board.workload"]["reserved_size"]) == size, "bad routing or page reservation")
        print("PASS", name, flush=True)

    run("opposite-channel-pairs")
    run("wrong-mask", "m", error="outside the selected channels")
    run("odd-panel-k", "k", error="Invalid panel GEMV shape")
    run("misaligned", shift=1, error="page-aligned bounds")
    run("beyond-dram", shift=GIB, error="page-aligned bounds")
    run("above-32GiB", gib=64, size=36*GIB)
    run("qwen7b-gate-panel32", "q", size=512 << 20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, default=(ROOT.parent/"gem5-placement/build/X86/gem5.fast" if (ROOT.parent/"gem5-placement/build/X86/gem5.fast").exists() else ROOT.parent/"gem5/build/X86/gem5.fast"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.simulator.resolve(), Path(temp))
