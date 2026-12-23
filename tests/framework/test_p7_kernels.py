"""P7 regression tests: 0-ULP AVX-512F Softmax, maskless AVX-512F Argmax,
Split-EMA cadence_p7.h, and Attention-Window Phase-Aware PIM (AW-PIM)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/placement"
sys.path[:0] = [str(ROOT / "python"), str(HERE)]


class SplitEmaTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("gcc"), "requires gcc")
    def test_split_ema_isolates_prefill_from_sampling(self):
        src = r"""
#include <assert.h>
#include <stdio.h>
#include "cadence_p7.h"
int main(void) {
    ace_cadence_t a = {0}, b = {0};
    /* Sampling / Decode latency varies 5x while Prefill 4L stays 80ms:
     * pre_1l_ns must remain identical at 20ms/layer in both traces! */
    for (int i = 0; i < 10; ++i) {
        ace_cadence_observe_split(&a, 80000000ULL, 10000000ULL, 4, 2);
        ace_cadence_observe_split(&b, 80000000ULL, 50000000ULL, 4, 2);
    }
    assert(a.pre_1l_ns == 20000000ULL && b.pre_1l_ns == 20000000ULL);
    assert(a.dec_ns == 10000000ULL && b.dec_ns == 50000000ULL);
    /* Under 100ms TPOT SLO, b has tighter budget (50ms -> K=2) vs a (90ms -> K=4) */
    uint32_t ka = ace_cadence_width(&a, 28, 2, 4, 2, 0, 0, 100000000ULL, 0);
    uint32_t kb = ace_cadence_width(&b, 28, 2, 4, 2, 0, 0, 100000000ULL, 0);
    assert(ka == 4 && kb == 2);
    puts("split_ema ok");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "split_ema"
            subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Werror",
                            "-I", ROOT / "tools/ace-run", "-x", "c", "-", "-o", exe],
                           text=True, input=src, check=True)
            out = subprocess.run([exe], text=True, stdout=subprocess.PIPE, check=True).stdout
        self.assertIn("split_ema ok", out)


@unittest.skipUnless(os.environ.get("ACE_SDE"), "source scripts/framework_env.sh for SDE")
class P7KernelSDETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.avx = cls.work / "ace_nn_ops_avx10.o"
        subprocess.run(["gcc", "-std=c11", "-O3", "-ffp-contract=off", "-mavx512f",
                        "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
                        *(f"-ffixed-xmm{i}" for i in range(16, 32)), "-fno-tree-vectorize",
                        "-I", ROOT / "include", "-c", ROOT / "runtime/ace_nn_ops_avx10.c",
                        "-o", cls.avx], check=True)

    def test_argmax_exact_ties_negatives_and_nonfinite_sde(self):
        src = r"""
#include "ace/Runtime/ace_hetero_runtime.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t ref_argmax(const float *x, unsigned n, int *nf) {
    *nf = 0;
    float best = -INFINITY;
    uint32_t tok = 0;
    for (unsigned i = 0; i < n; ++i) {
        if (!isfinite(x[i])) { *nf = 1; return 0; }
        if (x[i] > best) { best = x[i]; tok = i; }
    }
    return tok;
}

static void check(const float *x, unsigned n) {
    int nf_r = 0, nf_v = 0;
    uint32_t tr = ref_argmax(x, n, &nf_r);
    uint32_t tv = ace_argmax_fp32_avx10(x, n, &nf_v);
    if (nf_r != nf_v || (!nf_r && tr != tv)) {
        fprintf(stderr, "argmax mismatch n=%u nf=%d/%d tok=%u/%u\n", n, nf_v, nf_r, tv, tr);
        exit(1);
    }
}

int main(void) {
    const unsigned lens[] = {1, 15, 16, 63, 64, 255, 256, 257, 512, 1025, 152064};
    float *buf = (float *)calloc(152064, sizeof(float));
    assert(buf);
    for (unsigned li = 0; li < sizeof(lens)/sizeof(lens[0]); ++li) {
        unsigned n = lens[li];
        /* 1. All zeros -> index 0 */
        for (unsigned i = 0; i < n; ++i) buf[i] = 0.0f;
        check(buf, n);
        /* 2. All -FLT_MAX -> index 0 */
        for (unsigned i = 0; i < n; ++i) buf[i] = -FLT_MAX;
        check(buf, n);
        /* 3. Strictly increasing -> n-1 */
        for (unsigned i = 0; i < n; ++i) buf[i] = -1000.0f + (float)i * 0.01f;
        check(buf, n);
        /* 4. Ties within & across blocks */
        if (n >= 257) {
            for (unsigned i = 0; i < n; ++i) buf[i] = -5.0f;
            buf[63] = 3.25f; buf[64] = 3.25f; buf[256] = 3.25f; buf[n-1] = 3.25f;
            check(buf, n);
            int nf = 0;
            assert(ace_argmax_fp32_avx10(buf, n, &nf) == 63 && !nf);
        }
        /* 5. Nonfinite detection (NaN, +Inf, -Inf) at start, middle, tail */
        unsigned pos[3] = {0, n / 2, n - 1};
        float bads[3] = {NAN, INFINITY, -INFINITY};
        for (int p = 0; p < 3; ++p) {
            for (int b = 0; b < 3; ++b) {
                for (unsigned i = 0; i < n; ++i) buf[i] = 0.5f;
                buf[pos[p]] = bads[b];
                check(buf, n);
            }
        }
    }
    free(buf);
    puts("argmax_p7 ok");
    return 0;
}
"""
        exe = self.work / "test_argmax"
        cfile = self.work / "test_argmax.c"
        cfile.write_text(src)
        subprocess.run(["gcc", "-std=c11", "-O2", "-ffp-contract=off",
                        "-I", ROOT / "include", cfile,
                        *(ROOT / f"runtime/ace_{m}.c" for m in ("nn_ops", "kv_pool", "doorbell")),
                        self.avx, "-lm", "-o", exe], check=True)
        out = subprocess.run([os.environ["ACE_SDE"], "-future-ag", "--", str(exe)],
                             text=True, check=True, stdout=subprocess.PIPE, timeout=120).stdout
        self.assertIn("argmax_p7 ok", out)


class P7ServiceEvalArchiveTests(unittest.TestCase):
    def test_fresh_holdout_disjoint_and_awpim_gains(self):
        import p7_qwen7b_service_eval as p7svc
        for name, (lo, hi) in p7svc.FRESH_SPLITS.items():
            for kind in ("code", "conv"):
                rows = p7svc.load_fresh_split(kind, lo, hi)
                self.assertEqual(len(rows), 200)
        arch = HERE / "p7_qwen7b_service_eval.json"
        if not arch.is_file():
            self.skipTest("p7_qwen7b_service_eval.json not generated yet")
        data = json.loads(arch.read_text(encoding="utf-8"))
        for split_name in ("fresh_a_1600_1800", "fresh_b_3000_3200"):
            regs = data["splits"][split_name]
            for reg_name, pols in regs.items():
                # Zero-HW-cost AW-PIM must beat Legacy on SLO, overlap savings, and TPOT
                self.assertGreaterEqual(pols["p7_awpim_k4"]["good_of_1200"],
                                        pols["p7_legacy_k4"]["good_of_1200"])
                self.assertGreater(pols["p7_awpim_k4"]["total_saved_s"],
                                   pols["p7_legacy_k4"]["total_saved_s"] * 2.0)
                self.assertLess(pols["p7_awpim_k4"]["worst_tpot_p99_ms"],
                                pols["p7_legacy_k4"]["worst_tpot_p99_ms"])
                # Dynamic K2..4 dominates Fixed K=4 on SLO & TTFT
                self.assertGreaterEqual(pols["p7_awpim_dyn_k2_4"]["good_of_1200"],
                                        pols["p7_awpim_k4"]["good_of_1200"])
                self.assertLessEqual(pols["p7_awpim_dyn_k2_4"]["worst_ttft_p99_ms"],
                                     pols["p7_awpim_k4"]["worst_ttft_p99_ms"])
                # Cost-penalized Dual-RB has lower tok/J than zero-HW-cost AW-PIM
                self.assertGreater(pols["p7_awpim_k4"]["mean_tok_per_j"],
                                   pols["p7_drb_k4"]["mean_tok_per_j"])


if __name__ == "__main__":
    unittest.main()
