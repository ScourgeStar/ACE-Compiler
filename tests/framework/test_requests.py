"""Run with python3 -B tests/framework/test_requests.py -v."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.requests import decode_tokens, read_requests


MAX = (1 << 32) - 1
CFG = dict(vocab_size=8, max_position_embeddings=4, eos_token_id=2)
ROW = dict(id=11, prompt=[0, 7], max_new_tokens=3)
TEXT = dict(id=17, text="测试", max_new_tokens=1)


class RequestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "requests.json"
        self.tok = self.path.with_name("tokenizer.json")

    def read(self, rows, cfg=CFG, tokenizer=None):
        self.path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return read_requests(self.path, cfg, tokenizer)

    def test_arrivals_and_defaults(self):
        rows = [dict(ROW, id=MAX, arrival_epoch=MAX, eos_token=0), ROW,
                dict(ROW, id=1, eos_token=None), dict(ROW, id=8, arrival_epoch=1, eos_token=7)]
        self.assertEqual(self.read(rows), [
            dict(ROW, arrival_epoch=0, eos_token=None),
            dict(ROW, id=1, arrival_epoch=0, eos_token=None), rows[3], rows[0]])

    def test_prefill_samples_first_token(self):
        self.assertEqual(self.read([ROW])[0]["max_new_tokens"], 3)
        self.read([dict(ROW, prompt=[0]*4, max_new_tokens=1)])
        for prompt, cap in (([1, 2], 4), ([1]*5, 1)):
            with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
                self.read([dict(ROW, prompt=prompt, max_new_tokens=cap, eos_token=0)])

    def test_request_shape(self):
        for rows in (None, {}, ROW, [], [1], [{}], [ROW, ROW],
                     [dict(ROW, text="two sources")], [dict(ROW, eos_token_id=2)],
                     [dict(TEXT, text=None)], [dict(TEXT, text="")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.read(rows)
        for missing in ROW:
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                self.read([{key: v for key, v in ROW.items() if key != missing}])
        self.path.write_text("[{")
        with self.assertRaises(ValueError):
            read_requests(self.path, CFG)

    def test_numeric_bounds(self):
        for field, invalid in {
            "id": [0, -1, True, 1.0, "3", MAX + 1],
            "arrival_epoch": [-1, False, 1.0, None, MAX + 1],
            "prompt": [None, [], 3, "4", [False], [1.0], [-1], [8], ["2"]],
            "max_new_tokens": [0, True, 1.0, -1, MAX + 1],
            "eos_token": [-1, False, 2.0, 8, [1]],
        }.items():
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.read([dict(ROW, **{field: value})])
        for key in ("vocab_size", "max_position_embeddings"):
            for value in [None, 0, -1, True, 8.0, MAX + 1]:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.read([ROW], dict(CFG, **{key: value}))

    def test_token_ids_work_without_tokenizers(self):
        with patch.dict(sys.modules, {"tokenizers": None}):
            self.read([ROW], tokenizer=self.tok)
            with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                self.read([TEXT])
            with self.assertRaisesRegex(ValueError, "tokenizers"):
                self.read([TEXT], tokenizer=self.tok)
            with self.assertRaisesRegex(ValueError, "tokenizers"):
                decode_tokens(self.tok, [1])

    def test_local_tokenizer(self):
        tok = Mock()
        tok.encode.return_value = SimpleNamespace(ids=[1, 3])
        tok.decode.return_value = TEXT["text"]
        load = Mock(return_value=tok)
        module = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=load))
        with patch.dict(sys.modules, {"tokenizers": module}):
            rows = self.read([TEXT, ROW, dict(TEXT, id=1)], tokenizer=self.tok)
            load.assert_called_once_with(str(self.tok))
            tok.no_padding.assert_called_once_with()
            tok.no_truncation.assert_called_once_with()
            tok.encode.assert_called_with(TEXT["text"])
            self.assertEqual([r["prompt"] for r in rows], [[1, 3], [0, 7], [1, 3]])
            self.assertNotIn("text", rows[0])
            self.assertEqual(decode_tokens(self.tok, [1, 3]), TEXT["text"])
            tok.decode.assert_called_once_with([1, 3])
            for ids in [[], [8], [0]*5]:
                tok.encode.return_value = SimpleNamespace(ids=ids)
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    self.read([TEXT], tokenizer=self.tok)
            load.side_effect = Exception("invalid file")
            with self.assertRaisesRegex(ValueError, "invalid file"):
                self.read([TEXT], tokenizer=self.tok)

    def test_examples(self):
        for file, lengths, caps, epochs in [
            ("requests.json", [65, 64, 1, 129, 17], [5, 3, 1, 4, 2], list(range(5))),
            ("tiny.json", [2, 3, 1], [2, 2, 1], [0, 0, 0]),
        ]:
            for model in ("qwen", "llama"):
                cfg = json.loads((ROOT / f"models/{model}-tiny-cross.json").read_text())
                rows = read_requests(ROOT / "examples/framework" / file, cfg)
                self.assertEqual([len(r["prompt"]) for r in rows], lengths)
                self.assertEqual([r["max_new_tokens"] for r in rows], caps)
                self.assertEqual([r["arrival_epoch"] for r in rows], epochs)
                self.assertTrue(all(r["eos_token"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
