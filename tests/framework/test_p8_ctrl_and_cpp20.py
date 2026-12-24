"""P8.1 portable unit tests: C++20 runtime header compatibility and single-writer
ace_phase_ctrl.h state-machine / concurrency invariants."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
INC = ROOT / "include"


class Avx10Gem5OpcodeAuditTests(unittest.TestCase):
    def test_avx10_object_has_no_gem5_forbidden_opcodes(self):
        """Ensure runtime/ace_nn_ops_avx10.c (compiled with exact framework.py flags)
        never emits gem5 Patch-0008 unsupported opcodes, memory-source EVEX shifts, or zmm16..31."""
        import os, platform
        x86_cc = os.environ.get("ACE_X86_CC") or ("gcc" if platform.machine() == "x86_64" else shutil.which("x86_64-linux-gnu-gcc"))
        x86_objdump = (shutil.which("x86_64-conda-linux-gnu-objdump")
                       or shutil.which("x86_64-linux-gnu-objdump")
                       or ("objdump" if platform.machine() == "x86_64" and shutil.which("objdump") else None))
        if not x86_cc or not x86_objdump:
            self.skipTest("requires x86_64 gcc and objdump")
        forbidden = re.compile(
            r"\b(vblendv\w*|vpblendv\w*|vextracti128|vinserti128|vinsertf128"
            r"|vcmpless|vcmpltss|vcmpps|vcmpsd|kmov\w*|kand\w*|kor\w*)\b"
            r"|\bvps(?:rl|ll|ra)[dqw]\s+\$0x[0-9a-f]+,[^%]*\("
            r"|%[xyz]mm(1[6-9]|2[0-9]|3[01])\b"
        )
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td) / "ace_nn_ops_avx10.o"
            subprocess.run([
                x86_cc, "-O3", "-std=c11", "-ffp-contract=off",
                "-mavx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512dq",
                *(f"-ffixed-xmm{i}" for i in range(16, 32)),
                "-fno-tree-vectorize", "-Wa,-mx86-used-note=no", "-I", str(INC), "-c",
                str(ROOT / "runtime/ace_nn_ops_avx10.c"), "-o", str(obj),
            ], check=True)
            dis = subprocess.run([x86_objdump, "-d", str(obj)], text=True,
                                 stdout=subprocess.PIPE, check=True).stdout
        hits = [line.strip() for line in dis.splitlines() if forbidden.search(line)]
        self.assertEqual(hits, [], "gem5-unsupported opcodes/regs emitted:\n" + "\n".join(hits[:10]))


class RuntimeHeaderCpp20Tests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "requires g++")
    def test_all_runtime_headers_compile_under_cpp20(self):
        headers = sorted(p.name for p in (INC / "ace/Runtime").glob("*.h"))
        self.assertGreaterEqual(len(headers), 9)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "check_cpp20.cpp"
            lines = [f'#include "ace/Runtime/{name}"' for name in headers]
            lines.append("int main() { ace_phase_ctrl_t c{}; return (int)sizeof(c); }")
            src.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # Test both combined inclusion and individual inclusion under strict C++20.
            subprocess.run(["g++", "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                            "-I", str(INC), str(src)], check=True)
            for name in headers:
                one = Path(td) / f"one_{name}.cpp"
                one.write_text(f'#include "ace/Runtime/{name}"\nint main() {{ return 0; }}\n',
                               encoding="utf-8")
                subprocess.run(["g++", "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                                "-I", str(INC), str(one)], check=True)


class PhaseCtrlStateMachineTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("gcc"), "requires gcc")
    def test_single_writer_state_machine_and_concurrency(self):
        src = r"""
#define _POSIX_C_SOURCE 200112L
#include "ace/Runtime/ace_phase_ctrl.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>

static ace_model_config_t cfg_7b(void) {
    ace_model_config_t c = {0};
    c.hidden_size = 3584;
    c.num_q_heads = 28;
    c.num_kv_heads = 4;
    c.head_dim = 128;
    c.intermediate_size = 18944;
    c.num_layers = 28;
    c.chunk_m = 64;
    c.has_qkv_bias = 1;
    return c;
}

typedef struct {
    ace_phase_ctrl_t *ctrl;
    volatile int stop;
} thr_arg_t;

static void *dec_stress(void *arg) {
    thr_arg_t *a = (thr_arg_t *)arg;
    ace_phase_ctrl_t *c = a->ctrl;
    uint64_t tick = 1000000ULL;
    for (unsigned l = 0; l < 28; ++l) {
        uint64_t t0 = tick;
        uint32_t g = __atomic_load_n(&c->layer_gen, __ATOMIC_ACQUIRE);
        if (g != c->dec_seen_layer_gen) {
            c->dec_seen_layer_gen = g;
            c->dec_layer_wait_base = c->total_wait_used_ticks;
        }
        uint64_t w = 250000ULL;
        __atomic_store_n(&c->total_wait_used_ticks, c->total_wait_used_ticks + w, __ATOMIC_RELEASE);
        tick += 1600000ULL;
        ace_phase_ctrl_on_decode_layer_done(c, t0, tick, w);
    }
    return NULL;
}

int main(void) {
    ace_model_config_t cfg = cfg_7b();
    ace_phase_ctrl_t ctrl;

    /* 1. Large-slack 2P2D -> open_aux=0, initial gate=HOLD (0) */
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 448, 2, 1, 2, 2, 2, 2562, 0, 65536);
    assert(ctrl.gate == 0u && ctrl.open_aux == 0u && ctrl.rel_cold_free == 0u);
    assert(ctrl.layer_hold_budget_ticks > 0ULL && ctrl.layer_hold_budget_ticks == ctrl.total_hold_budget_ticks);

    /* 2. Moderate 2P14D -> init ratio ~61.14%, Tier-1 QKV & Tier-2 FFN hold */
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 448, 2, 1, 2, 14, 2, 2562, 0, 65536);
    double ratio = (double)ctrl.init_est_td_ticks / (double)ctrl.init_est_tp_ticks;
    assert(ratio > 0.60 && ratio < 0.62);
    ace_phase_ctrl_hold_tier1(&ctrl, 0);
    assert(ctrl.gate == 0u && ctrl.layer_hold_budget_ticks > 0ULL);
    ace_phase_ctrl_open(&ctrl);
    assert(ctrl.gate == 1u);
    ace_phase_ctrl_hold_tier1(&ctrl, 1);
    assert(ctrl.gate == 0u);
    ace_phase_ctrl_hold_ffn(&ctrl);
    assert(ctrl.gate == 0u && ctrl.p_ffn_held_cur_layer == 1u);

    /* 3. Tight-slack 2P14D long -> Tier-1 holds QKV, Tier-2 opens FFN cleanly (no mid-FFN skew) */
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 960, 2, 1, 2, 14, 2, 8066, 0, 65536);
    ace_phase_ctrl_hold_tier1(&ctrl, 0);
    assert(ctrl.gate == 0u);
    ace_phase_ctrl_hold_ffn(&ctrl);
    assert(ctrl.gate == 1u && ctrl.p_ffn_held_cur_layer == 0u);

    /* 4. Decode-dominated (est_td >= 1.15 * est_tp) -> immediate GO_FREE */
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 448, 2, 1, 1, 28, 2, 8066, 0, 65536);
    assert(ctrl.gate == 2u && ctrl.rel_cold_free == 1u && ace_phase_ctrl_is_free(&ctrl));
    /* Monotonic GO_FREE: hold/open cannot revert gate from 2 */
    ace_phase_ctrl_hold_tier1(&ctrl, 0);
    assert(ctrl.gate == 2u);
    ace_phase_ctrl_hold_ffn(&ctrl);
    assert(ctrl.gate == 2u);
    ace_phase_ctrl_open(&ctrl);
    assert(ctrl.gate == 2u);

    /* 5. Zero-layer edge cases -> immediate GO_FREE */
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 448, 2, 1, 0, 28, 2, 2562, 0, 65536);
    assert(ctrl.gate == 2u && ctrl.rel_cold_free == 1u);
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 448, 2, 1, 4, 0, 2, 2562, 0, 65536);
    assert(ctrl.gate == 2u && ctrl.rel_cold_free == 1u);

    /* 6. Legacy static mode -> infinite budgets, open_aux=0, final layer releases GO_FREE */
    ace_phase_ctrl_init_ex(&ctrl, &cfg, 64, 448, 2, 1, 4, 28, 2, 2562, 0, 4096, 1u);
    assert(ctrl.static_mode == 1u && ctrl.gate == 0u && ctrl.open_aux == 0u);
    assert(ctrl.layer_hold_budget_ticks == UINT64_MAX && ctrl.total_hold_budget_ticks == UINT64_MAX);
    ace_phase_ctrl_open_aux(&ctrl);
    assert(ctrl.gate == 0u);
    ace_phase_ctrl_open(&ctrl);
    assert(ctrl.gate == 1u && ctrl.rel_attn_open == 1u);
    ace_phase_ctrl_hold_tier1(&ctrl, 1);
    assert(ctrl.gate == 0u);
    ace_phase_ctrl_free_final(&ctrl);
    assert(ctrl.gate == 2u && ctrl.rel_final_layer == 1u);
    ace_phase_ctrl_hold_ffn(&ctrl);
    assert(ctrl.gate == 2u);

    /* 7. Single-writer concurrent Prefill + Decode stress test */
    ace_phase_ctrl_init(&ctrl, &cfg, 64, 448, 2, 1, 4, 28, 2, 2562, 0, 65536);
    thr_arg_t arg = {&ctrl, 0};
    pthread_t th;
    assert(pthread_create(&th, NULL, dec_stress, &arg) == 0);
    uint64_t ptick = 1000000ULL;
    for (unsigned pl = 0; pl < 4; ++pl) {
        ace_phase_ctrl_on_prefill_layer_start(&ctrl, ptick);
        ace_phase_ctrl_hold_tier1(&ctrl, 0);
        ace_phase_ctrl_open(&ctrl);
        ace_phase_ctrl_hold_tier1(&ctrl, 1);
        ace_phase_ctrl_record_prefill_stages(&ctrl, ptick + 3500000ULL, ptick + 9500000ULL);
        if (pl == 3) ace_phase_ctrl_free_final(&ctrl);
        ace_phase_ctrl_hold_ffn(&ctrl);
        ptick += 18000000ULL;
        ace_phase_ctrl_on_prefill_layer_done(&ctrl, 18000000ULL, ptick);
    }
    assert(pthread_join(th, NULL) == 0);
    assert(ctrl.gate == 2u && ctrl.p_trace_count == 4u && ctrl.d_trace_count == 28u);
    assert(ctrl.total_wait_used_ticks == 28ULL * 250000ULL);
    puts("phase_ctrl_ok");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "test_phase_ctrl"
            subprocess.run(["gcc", "-O2", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                            "-I", str(INC), "-x", "c", "-", "-o", str(exe)],
                           text=True, input=src, check=True)
            out = subprocess.run([str(exe)], text=True, stdout=subprocess.PIPE, check=True).stdout
        self.assertIn("phase_ctrl_ok", out)


if __name__ == "__main__":
    unittest.main()
