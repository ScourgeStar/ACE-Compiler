"""Test the application boundary, including actual SDE inference on 13950hx."""
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import (OPT, audit_execution, build, digest, encode, memory_layout,
                                    open_bundle, prepare_batch, read, run, write)

CONFIG = ROOT / "models/qwen-tiny-cross.json"
SAMPLES = ROOT / "examples/framework"
BATCH_EVENTS = [[0, 101, 0, 2], [1, 7, 101, 3], [2, 42, 7, 1],
                [3, 0, 7, 0], [4, 203, 101, 2]]
BATCH_DECODES = [[], [101], [7, 101], [7, 42], [101]]


class ProtocolTests(unittest.TestCase):
    def test_guest_budget_and_wire_format(self):
        requests = [dict(r, arrival_epoch=0, eos_token=None) for r in read(SAMPLES / "batch.json")]
        large = read(ROOT / "models/qwen2.5-7b.json")
        layout = prepare_batch(large, requests, 3, True, 2)
        self.assertEqual(layout["projection_bytes"], 13050576896)
        self.assertEqual(layout["memory_gib"], 32)
        self.assertEqual(layout["window_bytes"] % 4096, 0)
        self.assertIn(layout["window_bytes"] - layout["arena_bytes"], range(4096))
        with self.assertRaisesRegex(ValueError, "budget"):
            prepare_batch(large, requests, 3, True, 2, memory_gib=16)
        with self.assertRaisesRegex(ValueError, "legacy"):
            prepare_batch(large, requests, 3, False, abi=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch.bin"
            encode(path, requests, layout, True, False)
            # The guest reads the 64-bit byte size as two 32-bit words.
            header = struct.unpack_from("<8IQI", path.read_bytes())
            self.assertEqual(header, (0x41434531, 2, 3, 4, 6, 1, 0, 2, layout["window_bytes"], 101))
            old = prepare_batch(read(CONFIG), requests, 2, False, abi=1)
            path = Path(tmp) / "legacy.bin"
            encode(path, requests, old, False, True)
            self.assertEqual(struct.unpack_from("<8I", path.read_bytes()),
                             (0x41434531, 1, 2, 4, 6, 0, 1, 101))

    def test_arena_layout(self):
        config = read(CONFIG)
        self.assertEqual(memory_layout(config, 2, 132)["arena_bytes"], 726528)
        self.assertEqual(memory_layout(config, 2, 258)["vector_bytes"], 576+1088)
        self.assertEqual(memory_layout(config, 1024, 512)["kv_bytes"], 256 << 20)
        # KV alone fills the 32 GiB window, leaving no room for projections.
        with self.assertRaisesRegex(ValueError, "window"):
            memory_layout(dict(config, max_position_embeddings=1024), 65536, 1024)
        with self.assertRaisesRegex(ValueError, "capacity"):
            memory_layout(config, 1, 65)

    def test_decode_capacity(self):
        cfg, req = read(CONFIG), read(SAMPLES / "batch.json")
        for slots, batch, expected in ((3, 8, 3), (8, 8, 4), (3, 1, 1)):
            layout = prepare_batch(cfg, req, slots, False, decode_batch=batch)
            self.assertEqual(layout["decode_batch"], expected)
        with self.assertRaises(ValueError):
            prepare_batch(cfg, req, 3, False, decode_batch=0)
        with self.assertRaises(ValueError):
            prepare_batch(cfg, req, 3, False, decode_batch=2, abi=1)

    def test_reject_early_decode_and_slot_alias(self):
        requests = [dict(id=i, prompt=[1], arrival_epoch=0) for i in (1, 2)]
        results = [dict(id=1, token_ids=[3, 4]), dict(id=2, token_ids=[3])]
        plan = dict(chunk_m=64, layers=1, decode_commands_per_layer=15)
        g = dict(slots=[0, 1], events=[[0, 1, 0, 1], [1, 2, 1, 1]], epochs=2, chunks=2,
                 paired_steps=1, decode_steps=1, plan_callbacks=14, commands=15,
                 publications=2, arena_bytes=600000)
        layout = dict(slots=2, arena_bytes=600000, abi=1, decode_batch=1)
        audit_execution(g, requests, results, plan, layout, False)
        # A single-lane ABI 2 trace still requires explicit batch membership.
        with self.assertRaises(ValueError):
            audit_execution(dict(g, peak_decode_batch=1, paired_decode_steps=1),
                            requests, results, plan, dict(layout, abi=2), False)
        for bad in (dict(slots=[0, 0]), dict(events=[[0, 0, 2, 0]]), dict(commands=16)):
            with self.assertRaises(ValueError):
                audit_execution(dict(g, **bad), requests, results, plan, layout, False)

    def test_batch_protocol(self):
        requests = [dict(r, arrival_epoch=0) for r in read(SAMPLES / "batch.json")]
        results = [dict(id=r["id"], token_ids=[9]*r["max_new_tokens"]) for r in requests]
        plan = dict(chunk_m=64, layers=2, decode_commands_per_layer=15)
        layout = dict(slots=3, arena_bytes=600000, abi=2, decode_batch=2)
        g = dict(slots=[0, 1, 2, 1], events=BATCH_EVENTS, decode_batches=BATCH_DECODES,
                 epochs=5, chunks=4, paired_steps=3, paired_decode_steps=4, decode_steps=6,
                 peak_decode_batch=2, plan_callbacks=56, commands=180, publications=8,
                 arena_bytes=600000)
        audit_execution(g, requests, results, plan, layout, False)
        serial = dict(g, paired_steps=0, paired_decode_steps=0)
        audit_execution(serial, requests, results, plan, layout, True)
        with self.assertRaises(ValueError):
            audit_execution(dict(serial, paired_in_flight_ticks=1), requests, results, plan, layout, True)
        with self.assertRaises(ValueError):
            audit_execution(dict(g, events=[*BATCH_EVENTS[:-1], [6, 203, 101, 2]]),
                            requests, results, plan, layout, False)
        for change in (dict(peak_decode_batch=1), dict(paired_decode_steps=3), dict(paired_steps=4),
                       dict(decode_steps=5), dict(commands=150), dict(slots=[0, 1, 2, 0])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_execution(dict(g, **change), requests, results, plan, layout, False)
        # In epoch 2, request 42 is still in Prefill. Request 203 has yet to
        # acquire a slot. Neither can be the second member of the batch.
        for bad in ([], [7], [7, 7], [7, 42], [7, 203], [101, 7], [7, 101, 42]):
            batches = [*BATCH_DECODES[:2], bad, *BATCH_DECODES[3:]]
            with self.subTest(batch=bad), self.assertRaises(ValueError):
                audit_execution(dict(g, decode_batches=batches), requests, results, plan, layout, False)
        missing = dict(g)
        del missing["decode_batches"]
        for bad in (missing, dict(g, decode_batches=BATCH_DECODES[:-1]),
                    dict(g, decode_batches=BATCH_DECODES + [[]])):
            with self.assertRaises(ValueError):
                audit_execution(bad, requests, results, plan, layout, False)
        with self.assertRaises(ValueError):
            audit_execution(g, requests, results, plan, dict(layout, decode_batch=1), False)
        # Swapping the two ready requests preserves counts and dependencies,
        # but violates round-robin order even if the first ID is also updated.
        wrong = dict(g, events=[*BATCH_EVENTS[:2], [2, 42, 101, 1], *BATCH_EVENTS[3:]],
                     decode_batches=[*BATCH_DECODES[:2], [101, 7], *BATCH_DECODES[3:]])
        with self.assertRaises(ValueError):
            audit_execution(wrong, requests, results, plan, layout, False)


@unittest.skipUnless(os.getenv("ACE_TEST_FRAMEWORK") == "1", "requires ACE compiler and Intel SDE")
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name)
        cls.bundle = cls.tmp / "model"
        build(CONFIG, None, cls.bundle, Path(os.environ.get("ACE_OPT", OPT)))

    def test_reuse_and_slot_pressure(self):
        r = run(self.bundle, SAMPLES / "requests.json", self.tmp / "a", verify=True)
        self.assertTrue(r["verified"])
        self.assertEqual([len(o["token_ids"]) for o in r["requests"]], [5, 3, 1, 4, 2])
        self.assertEqual(r["execution"]["commands"], 300)
        self.assertEqual(r["execution"]["paired_steps"], 4)
        for slots in (1, 3):
            second = run(self.bundle, SAMPLES / "requests.json", self.tmp / f"slots{slots}",
                         slots=slots)
            self.assertEqual(second["requests"], r["requests"])
            if slots == 1:
                self.assertEqual(second["execution"]["paired_steps"], 0)
            else:
                self.assertIn(2, second["execution"]["slots"])

    def test_decode_batch(self):
        path, out = SAMPLES / "batch.json", self.tmp / "batch"
        r = run(self.bundle, path, out, slots=3, decode_batch=2, verify=True)
        self.assertTrue(r["verified"])
        self.assertEqual(r["memory"]["decode_batch"], 2)
        self.assertEqual([len(o["token_ids"]) for o in r["requests"]], [4, 3, 2, 1])
        for mode, paired, steps in (("cross", 3, 4), ("serial", 0, 0)):
            with self.subTest(mode=mode):
                g = read(out / f"sde-{mode}" / "execution.json")
                self.assertEqual(g["events"], BATCH_EVENTS)
                self.assertEqual(g["decode_batches"], BATCH_DECODES)
                self.assertEqual(g["slots"], [0, 1, 2, 1])
                self.assertEqual(g["peak_decode_batch"], 2)
                self.assertEqual(g["decode_steps"], 6)
                self.assertEqual(g["paired_steps"], paired)
                self.assertEqual(g["paired_decode_steps"], steps)
                self.assertEqual(g["commands"], 180)
                self.assertEqual(digest(out / f"sde-{mode}" / "actual.bin"), r["output_sha256"])
        # Run each request with its own session and compare all captured
        # tokens, logits and KV rows, including the reused slot's new owner.
        single = bytearray()
        for req, result in zip(read(path), r["requests"], strict=True):
            prompt = self.tmp / f"request-{req['id']}.json"
            target = prompt.with_suffix("")
            write(prompt, [req])
            one = run(self.bundle, prompt, target, slots=1, verify=True)
            self.assertEqual(one["requests"], [result])
            self.assertEqual(one["memory"]["decode_batch"], 1)
            single.extend((target / "sde-cross" / "actual.bin").read_bytes())
        self.assertEqual(single, (out / "sde-cross" / "actual.bin").read_bytes())

    def test_eos_and_idle_epochs(self):
        batch = [dict(id=9, prompt=[1, 9], max_new_tokens=5, eos_token=137),
                 dict(id=4, prompt=[1, 20, 87], max_new_tokens=4, eos_token=236,
                      arrival_epoch=200)]
        path = self.tmp / "eos.json"
        write(path, batch)
        r = run(self.bundle, path, self.tmp / "eos", policy="serial", verify=True)
        self.assertEqual([o["token_ids"] for o in r["requests"]], [[137], [228, 236]])
        self.assertEqual([o["finish_reason"] for o in r["requests"]], ["eos", "eos"])
        self.assertEqual(r["execution"]["slots"], [0, 0])
        self.assertEqual([e[0] for e in r["execution"]["events"]], [0, 200, 201])

    def test_odd_depth_and_context_boundary(self):
        # Exercise double buffering on the opposite parity, a narrower KV
        # panel, and one padded lane beyond the last permissible position.
        cfg = dict(read(ROOT / "models/llama-tiny-cross.json"), model_name="ABI fixture",
                   hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                   intermediate_size=128, num_hidden_layers=3,
                   max_position_embeddings=129, vocab_size=256)
        path = self.tmp / "odd.json"
        write(path, cfg)
        model = self.tmp / "odd"
        build(path, None, model, Path(os.environ.get("ACE_OPT", OPT)))
        req = self.tmp / "boundary.json"
        write(req, [dict(id=55, prompt=[1]*129, max_new_tokens=1),
                    dict(id=3, prompt=[1]*127, max_new_tokens=3),
                    dict(id=42, prompt=[0]*2, max_new_tokens=2)])
        r = run(model, req, self.tmp / "boundary", verify=True)
        self.assertEqual(r["memory"]["capacity"], 130)
        self.assertEqual([o["valid_kv"] for o in r["requests"]], [129, 129, 3])
        self.assertEqual(r["execution"]["commands"], 135)

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "optional local tokenizer")
    def test_local_tokenizer(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        tok = Tokenizer(models.WordLevel({f"word{i}": i for i in range(256)}, unk_token="word0"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(self.tmp / "tokenizer.json"))
        path = self.tmp / "text.json"
        write(path, [dict(id=123, text="word1 word9", max_new_tokens=2)])
        r = run(self.bundle, path, self.tmp / "text", tokenizer=self.tmp / "tokenizer.json")
        self.assertEqual(r["requests"][0]["text"], "word137 word53")

    def test_bundle_integrity(self):
        # A separate directory keeps the reusable test bundle immutable.
        broken = self.tmp / "broken"
        broken.mkdir()
        for name in ("manifest.json", "config.json", "weights.bin"):
            (broken / name).symlink_to(self.bundle / name)
        (broken / "plan.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "bundle mismatch"):
            open_bundle(broken)
        manifest = read(self.bundle / "manifest.json")
        self.assertTrue(all(digest(self.bundle / k) == v for k, v in manifest["sha256"].items()))


if __name__ == "__main__":
    unittest.main()
