import os
#!/usr/bin/env python3
"""Verify gem5 Patch 0016: sub-quantum refresh packing, cacheable-IO coherence,
Depth-64 async command ring, batched multi-vector GEMV, GQA multi-vector QK/PV,
and exact overlap accounting."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import SE, require

GEM5 = ROOT.parent / "gem5/build/X86/gem5.fast"
GIB = 1 << 30
MIB = 1 << 20

GUEST = r"""
#include "ace/Runtime/ace_addressed_pim.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void mmio_copy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n > 0) {
        size_t c = n > 4096 ? 4096 : n;
        memcpy(d, s, c);
        d += c;
        s += c;
        n -= c;
    }
}

static void regw(unsigned off, uint64_t val) {
    __asm__ volatile ("sfence" ::: "memory");
    *(volatile uint64_t *)(ACE_DOORBELL_VA + off) = val;
    __asm__ volatile ("mfence" ::: "memory");
}

static uint64_t regr(unsigned off) {
    __asm__ volatile ("lfence" ::: "memory");
    uint64_t v = *(volatile uint64_t *)(ACE_DOORBELL_VA + off);
    __asm__ volatile ("lfence" ::: "memory");
    return v;
}

static void ring_submit(uint32_t m_eff, uint32_t n, uint32_t k,
                        uint32_t ch_mask, uint64_t op, uint64_t owner,
                        uint64_t x_off, uint64_t w_off, uint64_t y_off) {
    regw(0x60, x_off);
    regw(0x68, w_off);
    regw(0x70, y_off);
    regw(0x78, op);
    regw(0x80, owner);
    regw(0x00, ((uint64_t)n << 32) | m_eff);
    regw(0x08, (2ULL << 32) | k);
    regw(0x10, (3ULL << 32) | ch_mask);
    regw(0x18, 1ULL);
    regw(0xA0, 1ULL);
}

static void ring_wait(uint64_t ticket) {
    regw(0xC8, 1ULL);
    while (regr(0xB0) < ticket) {
        for (volatile int i = 0; i < 32; ++i)
            __asm__ volatile ("pause");
    }
    regw(0xD0, 1ULL);
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    const char mode = argv[1][0];
    const uintptr_t base = 0x1000000000ULL;

    if (mode == 'q' || mode == 'c') {
        /* Large Qwen-7B Q-proj (3584 x 3584) BF16 GEMV to measure refresh sub-quantum
         * packing and cacheable-IO vector transfer vs legacy uncached copy. */
        const uint32_t k = 3584, n = 3584;
        const uint64_t x_off = 0;
        const uint64_t y_off = 16384;
        const uint64_t w_off = 1ULL << 20;
        uint16_t *w = (uint16_t *)(base + w_off);
        w[0] = 0x4000;                      /* 2.0 at (0, 0) */
        w[(size_t)(k - 1) * n + (n - 1)] = 0xbf80; /* -1.0 at (k-1, n-1) */
        w[(size_t)17 * n + 123] = 0x4040;   /* 3.0 at (17, 123) */

        static uint16_t host_x[3584];
        static float host_y[3584];
        host_x[0] = 0x4040;     /* 3.0 */
        host_x[17] = 0x4000;    /* 2.0 */
        host_x[k - 1] = 0x4080; /* 4.0 */

        ace_m5_work_begin();
        uint64_t t0 = regr(0x30);
        mmio_copy((void *)(base + x_off), host_x, (size_t)k * 2);
        uint64_t t1 = regr(0x30);
        ring_submit(1, n, k, 12, 1, 1, x_off, w_off, y_off);
        ring_wait(1);
        uint64_t t2 = regr(0x30);
        mmio_copy(host_y, (const void *)(base + y_off), (size_t)n * 4);
        uint64_t t3 = regr(0x30);
        ace_m5_work_end();

        if (host_y[0] != 6.0f || host_y[123] != 6.0f || host_y[n - 1] != -4.0f ||
            host_y[1] != 0.0f) {
            fprintf(stderr, "BAD GEMV: y0=%f y123=%f yn=%f\n",
                    host_y[0], host_y[123], host_y[n - 1]);
            return 2;
        }
        printf("ACE_RUN_JSON {\"x_ticks\":%" PRIu64 ",\"exec_ticks\":%" PRIu64
               ",\"y_ticks\":%" PRIu64 ",\"total_ticks\":%" PRIu64 "}\n",
               t1 - t0, t2 - t1, t3 - t2, t3 - t0);
        return 0;
    }

    if (mode == 'r') {
        /* Depth-64 async ring: submit 4 commands back-to-back across BOTH channel groups
         * (2 on Ch 0,1 + 2 on Ch 2,3) with batched m_eff=4, execute host work in flight,
         * verify bit-exact outputs and positive true overlap! */
        const uint32_t k = 256, n = 128, m_eff = 4;
        /* Window spans [DRAM/2 - 16MiB, DRAM/2 + 16MiB): low half = Ch 0,1, high half = Ch 2,3 */
        const uint64_t half = 16ULL << 20;
        const uint64_t w_even0 = 1ULL << 20;
        const uint64_t w_even1 = 2ULL << 20;
        const uint64_t w_odd0  = half + (1ULL << 20);
        const uint64_t w_odd1  = half + (2ULL << 20);
        const uint64_t x_off   = 0;
        const uint64_t y0 = 65536, y1 = 65536 + 8192, y2 = 65536 + 16384, y3 = 65536 + 24576;

        uint16_t *x = (uint16_t *)(base + x_off);
        for (uint32_t b = 0; b < m_eff; ++b) {
            x[b * k + 0] = (b == 0) ? 0x3f80 : (b == 1) ? 0x4000 : (b == 2) ? 0x4040 : 0x4080; /* 1,2,3,4 */
            x[b * k + 5] = 0x3f80; /* 1.0 */
        }
        uint16_t *we0 = (uint16_t *)(base + w_even0);
        uint16_t *we1 = (uint16_t *)(base + w_even1);
        uint16_t *wo0 = (uint16_t *)(base + w_odd0);
        uint16_t *wo1 = (uint16_t *)(base + w_odd1);
        we0[ace_panel32_index(k, 0, 0)] = 0x4000; /* 2.0 */
        we0[ace_panel32_index(k, 5, 33)] = 0xbf80; /* -1.0 */
        we1[ace_panel32_index(k, 0, 1)] = 0x4040; /* 3.0 */
        wo0[ace_panel32_index(k, 0, 2)] = 0x4080; /* 4.0 */
        wo1[ace_panel32_index(k, 0, 63)] = 0xc000; /* -2.0 */

        ace_m5_work_begin();
        ring_submit(m_eff, n, k, 3,  4, 1, x_off, w_even0, y0);
        ring_submit(m_eff, n, k, 12, 4, 2, x_off, w_odd0,  y1);
        ring_submit(m_eff, n, k, 3,  4, 3, x_off, w_even1, y2);
        ring_submit(m_eff, n, k, 12, 4, 4, x_off, w_odd1,  y3);
        uint64_t inflight = regr(0xB8);

        /* Useful host compute concurrent with all 4 in-flight PIM commands */
        volatile uint64_t acc = 0;
        for (int i = 0; i < 4000; ++i) acc += (uint64_t)i * 7ULL;

        ring_wait(4);
        ace_m5_work_end();

        const float *o0 = (const float *)(base + y0);
        const float *o1 = (const float *)(base + y1);
        const float *o2 = (const float *)(base + y2);
        const float *o3 = (const float *)(base + y3);
        for (uint32_t b = 0; b < m_eff; ++b) {
            float s = (float)(b + 1);
            if (o0[b * n + 0] != 2.0f * s || o0[b * n + 33] != -1.0f ||
                o1[b * n + 2] != 4.0f * s || o2[b * n + 1] != 3.0f * s ||
                o3[b * n + 63] != -2.0f * s) {
                fprintf(stderr, "BAD RING b=%u: %f %f %f %f %f\n",
                        b, o0[b*n], o0[b*n+33], o1[b*n+2], o2[b*n+1], o3[b*n+63]);
                return 3;
            }
        }
        printf("ACE_RUN_JSON {\"inflight\":%" PRIu64 ",\"host_acc\":%" PRIu64 "}\n",
               inflight, (uint64_t)acc);
        return 0;
    }

    if (mode == 'g' || mode == 's') {
        /* Compare GQA Multi-Vector Attention (mode 'g': m_eff=7, 1 QK + 1 PV)
         * vs 7 separate single-head Attention calls (mode 's': 7 QK + 7 PV)
         * on Qwen-7B head shape (head_dim=128, S=512, kv_width=512). */
        const uint32_t dh = 128, S = 512, kv_w = 512, g = 7;
        const uint64_t k_off = 1ULL << 20;
        const uint64_t v_off = 2ULL << 20;
        const uint64_t x_off = 0;
        const uint64_t y_qk  = 65536;
        const uint64_t y_pv  = 131072;

        uint16_t *pk = (uint16_t *)(base + k_off);
        uint16_t *pv = (uint16_t *)(base + v_off);
        pk[ace_panel32_index(S, 0, 0)] = 0x4000;      /* K[t=0, d=0] = 2.0 */
        pk[ace_panel32_index(S, 511, 127)] = 0xbf80;  /* K[t=511, d=127] = -1.0 */
        pv[ace_panel32_index(S, 0, 3)] = 0x4040;      /* V[t=0, d=3] = 3.0 */
        pv[ace_panel32_index(S, 511, 126)] = 0x4080;  /* V[t=511, d=126] = 4.0 */

        uint16_t *x = (uint16_t *)(base + x_off);
        for (uint32_t h = 0; h < g; ++h) {
            uint16_t val = (h == 0) ? 0x3f80 : (h == 1) ? 0x4000 : (h == 2) ? 0x4040 :
                           (h == 3) ? 0x4080 : (h == 4) ? 0x40a0 : (h == 5) ? 0x40c0 : 0x40e0; /* 1..7 */
            x[h * dh + 0] = val;
            x[h * dh + 127] = 0x4000; /* 2.0 */
        }
        /* Publish KV before ROI */
        regw(0x60, k_off);
        regw(0x68, v_off);
        regw(0x70, S);
        regw(0x80, 1);
        regw(0x88, ((uint64_t)kv_w << 32) | S);

        uint16_t *p_in = (uint16_t *)(base + 16384);
        for (uint32_t h = 0; h < g; ++h) {
            uint16_t val = (h == 0) ? 0x3f80 : (h == 1) ? 0x4000 : (h == 2) ? 0x4040 :
                           (h == 3) ? 0x4080 : (h == 4) ? 0x40a0 : (h == 5) ? 0x40c0 : 0x40e0;
            p_in[h * S + 0] = val;
            p_in[h * S + 511] = 0x3f80;
        }

        ace_m5_work_begin();
        if (mode == 'g') {
            ring_submit(g, S, dh, 12, 5, 1, x_off, k_off, y_qk);
            ring_submit(g, dh, S, 12, 6, 1, 16384, v_off, y_pv);
            ring_wait(2);
        } else {
            uint64_t t = 0;
            for (uint32_t h = 0; h < g; ++h) {
                ring_submit(1, S, dh, 12, 2, 1, x_off + h * dh * 2, k_off, y_qk + h * S * 4);
                ring_wait(++t);
            }
            for (uint32_t h = 0; h < g; ++h) {
                ring_submit(1, dh, S, 12, 3, 1, 16384 + h * S * 2, v_off, y_pv + h * dh * 4);
                ring_wait(++t);
            }
        }
        ace_m5_work_end();

        const float *qk = (const float *)(base + y_qk);
        const float *pv_out = (const float *)(base + y_pv);
        for (uint32_t h = 0; h < g; ++h) {
            float s = (float)(h + 1);
            if (qk[h * S + 0] != 2.0f * s || qk[h * S + 511] != -2.0f ||
                pv_out[h * dh + 3] != 3.0f * s || pv_out[h * dh + 126] != 4.0f) {
                fprintf(stderr, "BAD GQA h=%u: qk=(%f,%f) pv=(%f,%f)\n",
                        h, qk[h*S], qk[h*S+511], pv_out[h*dh+3], pv_out[h*dh+126]);
                return 4;
            }
        }
        printf("ACE_RUN_JSON {\"g\":%u,\"ok\":1}\n", g);
        return 0;
    }

    return 9;
}
"""


def run_case(sim, guest, dest, mode, *, qdiv=2, cacheable=False, base=None, win=64 * MIB):
    cmd = [
        str(sim), "-d", str(dest), str(SE),
        "--placement", "isolated_ch", "--addressed-pim", "--pim-detail",
        "--wide-pim", "--wide-mmio", "--pim-window-bytes", str(win),
        "--pim-quantum-divisor", str(qdiv),
    ]
    if base is not None:
        cmd += ["--pim-window-base", str(base)]
    if cacheable:
        cmd.append("--pim-cacheable-io")
    cmd += [str(guest), mode]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=int(__import__("os").environ.get("ACE_GEM5_TIMEOUT", "600")))
    if res.returncode:
        raise RuntimeError(f"{dest.name} failed:\n{res.stdout[-1500:]}")
    summary = json.loads((dest / "summary.json").read_text())
    stats = (dest / "stats.txt").read_text().split("---------- Begin Simulation Statistics ----------")[1]
    stats = stats.split("---------- End Simulation Statistics", 1)[0]
    misses = [int(x) for x in re.findall(r"pimRefreshDeadlineMisses\s+(\d+)", stats)]
    require(misses and all(m == 0 for m in misses), f"{dest.name}: refresh deadline miss! {misses}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulator", type=Path, default=GEM5)
    args = p.parse_args()
    sim = args.simulator.resolve()
    with tempfile.TemporaryDirectory(prefix="ace-ring-0016-") as tmp:
        work = Path(tmp)
        guest = work / "ring_guest"
        subprocess.run([
            os.environ.get("ACE_X86_CC", "gcc"), "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            "-static", "-no-pie", "-DACE_GEM5_DOORBELL",
            "-DACE_DOORBELL_VA=0x2000000000ULL", "-I", str(ROOT / "include"),
            str(ROOT / "runtime/ace_doorbell.c"), "-x", "c", "-", "-o", str(guest),
        ], input=GUEST, text=True, check=True)

        # 1. Qwen-7B Q-proj (3584x3584): Legacy (qdiv=2, uncached) vs Sub-Quantum (qdiv=8) vs +Cacheable IO
        q_leg = run_case(sim, guest, work / "q_legacy", "q", qdiv=2, cacheable=False)
        q_sub = run_case(sim, guest, work / "q_subq8", "q", qdiv=8, cacheable=False)
        q_opt = run_case(sim, guest, work / "q_subq8_cache", "c", qdiv=8, cacheable=True)
        require(q_sub["roi_us"] < q_leg["roi_us"] * 0.80,
                f"Expected sub-quantum speedup: leg={q_leg['roi_us']:.1f} sub={q_sub['roi_us']:.1f}")
        require(q_opt["roi_us"] < q_sub["roi_us"] * 0.65,
                f"Expected cacheable-IO speedup: sub={q_sub['roi_us']:.1f} opt={q_opt['roi_us']:.1f}")
        require(q_opt["ring_counters"]["pimCoherenceTicks"] > 0, "Missing coherence accounting")
        print(f"PASS Qwen7B-Q (3584x3584): legacy={q_leg['roi_us']:.1f}us -> "
              f"subq8={q_sub['roi_us']:.1f}us ({q_leg['roi_us']/q_sub['roi_us']:.2f}x) -> "
              f"subq8+cacheIO={q_opt['roi_us']:.1f}us ({q_leg['roi_us']/q_opt['roi_us']:.2f}x total!)",
              flush=True)

        # 2. Depth-64 Async Ring across BOTH channel groups + m_eff=4 + True Overlap
        r = run_case(sim, guest, work / "ring_dual_group", "r",
                     qdiv=8, cacheable=True, base=GIB - 16 * MIB, win=32 * MIB)
        rc = r["ring_counters"]
        require(r["guest_metrics"]["inflight"] == 4, f"Expected 4 in-flight cmds, got {r['guest_metrics']}")
        require(rc["pimRingCommands"] == 4 and rc["pimMultiVecOps"] == 4, f"Bad ring stats {rc}")
        require(rc["pimTrueOverlapTicks"] > 0 and rc["pimActiveWindowTicks"] >= rc["pimTrueOverlapTicks"],
                f"Expected positive true hardware overlap, got {rc}")
        print(f"PASS Async-Ring (4x batched m=4, dual-ch-group): roi={r['roi_us']:.2f}us, "
              f"active={rc['pimActiveWindowTicks']/1e6:.2f}us, overlap={rc['pimTrueOverlapTicks']/1e6:.2f}us, "
              f"wait={rc['pimHostWaitTicks']/1e6:.2f}us", flush=True)

        # 3. GQA Multi-Vector Attention (g=7, Qwen-7B head_dim=128, S=512) vs 7x Single-Head
        g_single = run_case(sim, guest, work / "gqa_single", "s", qdiv=8, cacheable=True)
        g_multi  = run_case(sim, guest, work / "gqa_multi",  "g", qdiv=8, cacheable=True)
        b_s = g_single["detail_counters"]["pimBurstBytes"]
        b_m = g_multi["detail_counters"]["pimBurstBytes"]
        require(b_s == 7 * b_m, f"Expected exact 7x KV burst reduction: single={b_s} multi={b_m}")
        require(g_multi["roi_us"] < g_single["roi_us"] * 0.50,
                f"Expected >2.0x GQA speedup: single={g_single['roi_us']:.1f} multi={g_multi['roi_us']:.1f}")
        print(f"PASS GQA-7x Attention (S=512, dh=128): single={g_single['roi_us']:.1f}us (bursts={b_s}B) -> "
              f"GQA-multi={g_multi['roi_us']:.1f}us (bursts={b_m}B, 7.0x less DRAM, "
              f"{g_single['roi_us']/g_multi['roi_us']:.2f}x faster!)", flush=True)


if __name__ == "__main__":
    main()
