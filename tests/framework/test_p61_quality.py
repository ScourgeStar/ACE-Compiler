"""Check dimensions, reference identity and numerical limits of the SDE evidence."""
import hashlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"tests/framework")]
from ace_compiler.framework import digest, read
import qwen7b_reference as pinned


class HybridCapture(unittest.TestCase):
    def test_pinned_qwen_trajectory(self):
        data = read(ROOT/"experiments/placement/p61_quality_qwen.json")
        prior = read(pinned.REFERENCE)
        expected = dict(engine="sde", revision=pinned.REVISION, layers=28, tensor_parallel=4,
                        ffn_tensor_parallel=8, prefill_threads=8, decode_thread=True, pim_lm_head=True,
                        placement="shared", slice_layers=4, commands=28*(7+2*4)+3,
                        weights_sha256=pinned.EXPORTED, paired_steps=1, passed=True,
                        transformers_reference_sha256=digest(pinned.REFERENCE),
                        shard_index_sha256=pinned.FILES["model.safetensors.index.json"])
        self.assertTrue(expected.items() <= data.items())
        self.assertEqual(set(data["raw_sha256"]), {"batch.bin", "actual.bin", "execution.json"})
        for sha in [data["elf_sha256"], data["bundle_sha256"], data["sde_sha256"],
                    *data["raw_sha256"].values()]:
            self.assertRegex(sha, "^[a-f0-9]{64}$")
        self.assertIn("tests/framework/oracle_hybrid.py", data["code_sha256"])
        self.assertIn("experiments/placement/p61_quality_qwen.py", data["code_sha256"])
        for name, sha in data["code_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), sha)
        self.assertEqual(data["atol_strict"], 1e-2)
        for item, ref in zip(data["requests"], prior["requests"], strict=True):
            n = len(ref["token_ids"])
            rows = len(ref["prompt"]) + n - 1
            self.assertTrue(item["passed"] and item["transformers_match"] and item["token_match"])
            self.assertEqual(item["id"], ref["id"])
            self.assertEqual(item["common_input_steps"], n)
            self.assertEqual(item["checked_logits"], n*152064)
            self.assertEqual(item["checked_kv"], rows*28*2*4*128)
            self.assertEqual(item["max_abs_kv"], max(item["max_abs_k"], item["max_abs_v"]))
            for key in ("max_abs_logits", "max_abs_kv"):
                self.assertTrue(0 <= item[key] < data["atol_strict"])


if __name__ == "__main__":
    unittest.main()
