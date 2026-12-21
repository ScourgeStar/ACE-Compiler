"""Check the Qwen 28-layer analytical model against the runtime queue and planner."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/placement"))
import p3_qwen7b_azure_sim as model

CALIBRATION = ROOT / "experiments/placement/p3_qwen7b_summary.json"


class AnalyticalReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = model.extract_calibration(CALIBRATION)["shared_4ch_cross"]
        cls.cfg = model.normalize_config(model.read(model.QWEN7B_CFG_PATH))

    def test_capacity_physical_pools(self):
        # With G=4 the 28-layer splits are 16+12. 24 GiB is projection-only.
        for policy, expected in {
            "shared": (42, 79, 225), "g4": (20, 52, 180), "g_half": (31, 68, 214),
            "full": (0, 17, 90), "selective_12.5": (17, 54, 200),
        }.items():
            with self.subTest(policy=policy):
                actual = tuple(model.qwen7b_slot_capacity(self.cfg, policy, mem) for mem in (24, 32, 64))
                self.assertEqual(actual, expected)
        with self.assertRaisesRegex(ValueError, "Decode batch"):
            model.qwen7b_slot_capacity(self.cfg, "g4", 32, decode_batch=0)

    def test_trace_reserves_generation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.csv"
            path.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n"
                            "2023-11-16 18:17:03.9799600,4096,257\n"
                            "2023-11-16 18:17:04.9799600,3969,128\n", encoding="utf-8")
            stats = {}
            trace = model.load_azure_trace(path, clipping=stats)
            self.assertEqual(trace, [(0, 3841, 256), (1, 3969, 128)])
            self.assertEqual(stats["trimmed_for_total"], 1)
            self.assertEqual(stats["prompt_tokens_trimmed_for_total"], 255)
            self.assertEqual(stats["generation_clamped"], 1)
            self.assertEqual(stats["max_kv_rows"], 4096)
        with self.assertRaisesRegex(ValueError, "capacity exceeded"):
            model.simulate_trace([(0, 4096, 2)], self.system, slots=4)

    def test_non_divisible_slices_conserve_prefill(self):
        events = []
        args = ([(0, 65, 1)], self.system)
        whole = model.simulate_trace(*args, slots=1)
        split = model.simulate_trace(*args, slots=1, prefill_slice_layers=10, events=events)
        self.assertEqual((whole["prefill_chunks"], whole["prefill_slices"]), (2, 2))
        self.assertEqual((split["prefill_chunks"], split["prefill_slices"]), (2, 6))
        self.assertAlmostEqual(split["elapsed_s"], whole["elapsed_s"])
        self.assertAlmostEqual(split["energy_j"], whole["energy_j"])
        self.assertAlmostEqual(split["ttft_p99_ms"], whole["elapsed_s"] * 1000)
        self.assertIsNone(split["tpot_p99_ms"])
        self.assertEqual([e["chunk"] for e in events], [64, 64, 64, 1, 1, 1])
        self.assertEqual([(e["layer_begin"], e["layer_end"]) for e in events],
                         [(0, 10), (10, 20), (20, 28)] * 2)
        self.assertAlmostEqual(events[2]["end_s"] - events[2]["start_s"], self.system["pre64_s"] * 8/28)
        for k in (-1, 29, 0.5):
            with self.assertRaisesRegex(ValueError, "prefill_slice_layers"):
                model.simulate_trace(*args, slots=1, prefill_slice_layers=k)

    def test_multiple_decode_batches_and_first_token(self):
        args = ([(0, 16, 10), (0, 64, 2)], self.system)
        base = model.simulate_trace(*args, slots=2)
        events = []
        split = model.simulate_trace(*args, slots=2, prefill_slice_layers=4, events=events)
        self.assertEqual((base["paired_batches"], split["paired_batches"]), (1, 7))
        self.assertEqual(base["decode_steps"], split["decode_steps"])
        self.assertEqual([e["decodes"] for e in events[:14]], [[]] * 7 + [[1]] * 7)
        self.assertEqual(events[14]["decodes"], [2, 1])
        self.assertEqual((events[14]["layer_begin"], events[14]["layer_end"]), (0, 0))
        self.assertTrue(model.simulate_trace(*args, slots=0)["oom"])

    def test_serial_and_unpaired_skew_tail(self):
        plans = model.extract_calibration(CALIBRATION)
        trace = [(0, 16, 10), (0, 64, 2)]
        for key, paired in (("shared_4ch_serial", 0), ("shared_4ch_cross", 7),
                            ("g_half_cross", 4), ("g4_28l_cross", 6)):
            with self.subTest(key=key):
                r = model.simulate_trace(trace, plans[key], slots=2, prefill_slice_layers=4)
                self.assertEqual(r["co_scheduled_batches"], 7)
                self.assertEqual(r["paired_batches"], paired)

    def test_queue_event_equivalence(self):
        # Feed the same simultaneous arrivals to the actual C queue. Include
        # tail chunks, slot reuse, unequally sized slices and Decode rotation.
        trace = [(0, 16, 33), (0, 131, 12), (0, 64, 3), (0, 65, 2), (0, 1, 4)]
        driver = r"""
#include <assert.h>
#include <stdio.h>
#include "ace/Runtime/ace_queue.h"

int main(void) {
    unsigned slots, batch, width;
    ace_queue_request_t requests[5] = {0};
    assert(scanf("%u%u%u", &slots, &batch, &width) == 3);
    for (unsigned i = 0; i < 5; ++i) {
        requests[i].id = i+1;
        requests[i].eos_token = ACE_QUEUE_NONE;
        assert(scanf("%u%u", &requests[i].prompt_len, &requests[i].max_new_tokens) == 2);
    }
    ace_queue_t q = {0};
    ace_queue_plan_t p;
    uint32_t tokens[5] = {0};
    assert(!ace_queue_init_batch(&q, requests, 5, slots, 64, batch));
    assert(!ace_queue_set_prefill_slices(&q, 28, width));
    int rc;
    while ((rc = ace_queue_next(&q, &p)) == 1) {
        printf("%u %u %u %u", p.prefill == ACE_QUEUE_NONE ? 0 : p.prefill+1,
               p.chunk, p.layer_begin, p.layer_end);
        for (unsigned j = 0; j < p.decode_count; ++j) printf(" %u", p.decodes[j]+1);
        putchar('\n');
        int sample = p.layer_end == 28 &&
            q.items[p.prefill].prefilled + p.chunk == requests[p.prefill].prompt_len;
        assert(!ace_queue_commit_batch(&q, sample ? 0 : ACE_QUEUE_NONE, tokens, p.decode_count));
    }
    assert(!rc);
    ace_queue_destroy(&q);
}
"""
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "queue"
            subprocess.run(["cc", "-I", ROOT / "include", "-std=c11", "-x", "c", "-",
                            ROOT / "runtime/ace_queue.c", "-o", exe], input=driver, text=True, check=True)
            for slots, batch, width in [(1, 4, 10), (3, 1, 4), (4, 2, 9), (3, 2, 0), (5, 4, 28)]:
                with self.subTest(slots=slots, batch=batch, width=width):
                    inputs = f"{slots} {batch} {width}\n" + "".join(f"{c} {g}\n" for _, c, g in trace)
                    actual = subprocess.check_output([exe], input=inputs, text=True, timeout=10)
                    events = []
                    model.simulate_trace(trace, self.system, slots=slots, decode_batch=batch,
                                         prefill_slice_layers=width, events=events)
                    self.assertEqual([[e["prefill"], e["chunk"], e["layer_begin"], e["layer_end"],
                                       *e["decodes"]] for e in events],
                                     [list(map(int, line.split())) for line in actual.splitlines()])

    def test_cli_fixed_and_normalized(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            out = Path(d) / "projection.json"
            args = ["--qwen7b-json", str(CALIBRATION), "--out", str(out), "--max-reqs", "2"]
            for extra, expected_rate, width in [([], .020, 0), (["--load-mode", "normalized",
                                                                  "--prefill-slice-layers", "4"], .029, 4)]:
                model.main(args + extra)
                report = model.read(out)
                assumptions = report["assumptions"]
                self.assertEqual(assumptions["capacity"]["kv_bytes_per_slot"], 224 << 20)
                self.assertEqual(assumptions["prefill_slice_layers"], width)
                self.assertEqual(assumptions["trace_clipping"]["azure_code"]["requests"], 2)
                lp = [r for r in report["azure_7b_runs"] if r["trace"] == "azure_conv"
                      and r["dram"] == "lpddr5x_8ch" and r["system"] == "shared_4ch_cross"]
                self.assertEqual(lp[2]["offered_rps"], expected_rate)
                self.assertAlmostEqual(lp[2]["ttft_slo_s"], 120 * .020 / expected_rate)
                self.assertAlmostEqual(lp[2]["tpot_slo_s"], .5 * .020 / expected_rate)
                self.assertEqual(lp[2]["prefill_slices"], lp[2]["prefill_chunks"] * (7 if width else 1))


if __name__ == "__main__":
    unittest.main()
