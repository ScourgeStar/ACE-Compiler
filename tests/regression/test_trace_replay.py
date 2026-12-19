"""Trace regressions. Run from the repo root with python3 -B tests/regression/test_trace_replay.py."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "exp4_full_graph"))
import exp4_trace_replay as replay


POLICIES = ("cpu_only", "serial_hetero", "shared_ddr", "static_iso_staged",
            "static_iso_pingpong", "ace_compiler")
MODEL = replay.QWEN25_7B
HW = replay.make_hw_presets()["ddr5_4ch_rank"]


class ReplayTest(unittest.TestCase):
    def simulate(self, reqs, policy, **kwargs):
        with patch.object(replay, "plan_epoch", wraps=replay.plan_epoch) as planner:
            result = replay.run_open_loop_serving(reqs, policy, MODEL, HW, **kwargs)
        work = [(c.args[3], c.args[4]) for c in planner.call_args_list]
        self.assertTrue(all(0 <= p <= result["chunk_m"] and 0 <= b <= result["max_batch"]
                            for p, b in work))
        self.assertEqual(result["peak_decode_batch"], max(b for _, b in work))
        self.assertEqual(result["completed_requests"], len(reqs))
        self.assertEqual(result["prompt_tokens"], sum(r.prompt_tokens for r in reqs))
        self.assertEqual(result["generated_tokens"], sum(r.gen_tokens for r in reqs))
        return work

    def test_simultaneous_arrivals_beyond_limit(self):
        # Make the token budget larger than the Decode cap so no policy
        # accidentally passes because it ran out of Prefill tokens.
        burst = [replay.TraceReq(i, 0.0, 1, 2) for i in range(129)]
        for policy in POLICIES:
            with self.subTest(policy=policy):
                work = self.simulate(burst, policy, chunk_m_sync=256, chunk_m_async=256,
                                     max_batch=128)
                self.assertEqual(work, [(128, 0), (0, 128), (1, 0), (0, 1)])

    def test_existing_batch_and_one_token_completions(self):
        reqs = [replay.TraceReq(0, 0, 1, 5), replay.TraceReq(1, 0.001, 1, 2),
                replay.TraceReq(2, 0.001, 1, 1), replay.TraceReq(3, 0.001, 1, 3)]
        for policy in POLICIES:
            with self.subTest(policy=policy):
                work = self.simulate(reqs, policy, max_batch=2)
                # One free slot allows one new decoder plus the request
                # completing with its first token at the end of Prefill.
                self.assertEqual(work[:2], [(1, 0), (2, 1)])

    def test_common_default_and_partial_prompts(self):
        reqs = [replay.TraceReq(0, 0, 257, 1)]
        for policy in POLICIES:
            with self.subTest(policy=policy):
                self.assertEqual(self.simulate(reqs, policy), [(128, 0), (128, 0), (1, 0)])
                work = self.simulate(reqs, policy, chunk_m_sync=64, chunk_m_async=256)
                self.assertEqual(work[0][0], 64 if policy in POLICIES[:2] else 256)

    def test_no_progress_limits_rejected(self):
        reqs = [replay.TraceReq(0, 0, 1, 2)]
        for key in ("chunk_m_sync", "chunk_m_async", "max_batch"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.run_open_loop_serving(reqs, "serial_hetero", MODEL, HW, **{key: 0})

    def test_worker_and_calibration_share_limits(self):
        reqs = [replay.TraceReq(i, 0.0, 1, 2) for i in range(6)]
        limits = dict(chunk_m=5, max_batch=2)
        for policy in POLICIES:
            _, result = replay._eval_job((0, reqs, policy, MODEL, HW, 6000, 120, 0.02), **limits)
            self.assertEqual((result["chunk_m"], result["peak_decode_batch"]), (5, 2))
        with patch.object(replay, "run_open_loop_serving", wraps=replay.run_open_loop_serving) as run:
            replay.calibrate_residual_margin(reqs, MODEL, HW, 0.18, 6000, 120, **limits)
        self.assertTrue(run.called)
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["chunk_m_sync"], 5)
            self.assertEqual(call.kwargs["chunk_m_async"], 5)
            self.assertEqual(call.kwargs["max_batch"], 2)


if __name__ == "__main__":
    unittest.main()
