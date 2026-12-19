"""Read arrival-ordered inference requests, optionally using a local tokenizer."""

import json
from pathlib import Path


_MAX = (1 << 32) - 1
_FIELDS = {"id", "arrival_epoch", "prompt", "text", "max_new_tokens", "eos_token"}


def _uint(value, name, low=0, high=_MAX):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _load_tokenizer(path):
    if path is None:
        raise ValueError("Text input requires a local tokenizer.json")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Text input/output requires the optional 'tokenizers' package") from exc
    try:
        tok = Tokenizer.from_file(str(path))
        # Serialized settings must not silently alter the number of input rows.
        tok.no_padding()
        tok.no_truncation()
        return tok
    except Exception as exc:
        raise ValueError(f"Cannot load local tokenizer {path}: {exc}") from exc


def read_requests(path: Path, cfg: dict, tokenizer: Path | None = None) -> list[dict]:
    return normalize_requests(json.loads(Path(path).read_text(encoding="utf-8")), cfg, tokenizer)


def normalize_requests(rows, cfg: dict, tokenizer: Path | None = None) -> list[dict]:
    """Validate requests and preserve file order within each arrival epoch.

    Generation includes the sample at the final prompt row. Missing or null
    eos_token disables early termination, regardless of the model defaults.
    """
    if not isinstance(cfg, dict):
        raise ValueError("Expected a model configuration object")
    vocab = _uint(cfg.get("vocab_size"), "vocab_size", 1)
    limit = _uint(cfg.get("max_position_embeddings"), "max_position_embeddings", 1)
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX:
        raise ValueError("Expected a nonempty JSON array of requests")
    seen, requests, tok = set(), [], None
    for i, row in enumerate(rows):
        label = f"requests[{i}]"
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be an object")
        unknown = row.keys() - _FIELDS
        if unknown:
            raise ValueError(f"{label} has unknown fields: {sorted(unknown)}")
        rid = _uint(row.get("id"), f"{label}.id", 1)
        if rid in seen:
            raise ValueError(f"{label} has duplicate id {rid}")
        seen.add(rid)
        arrival = _uint(row.get("arrival_epoch", 0), f"{label}.arrival_epoch")
        cap = _uint(row.get("max_new_tokens"), f"{label}.max_new_tokens", 1)
        eos = row.get("eos_token")
        if eos is not None:
            _uint(eos, f"{label}.eos_token", high=vocab - 1)
        if ("prompt" in row) == ("text" in row):
            raise ValueError(f"{label} requires exactly one of prompt and text")
        if "text" in row:
            if not isinstance(row["text"], str) or not row["text"]:
                raise ValueError(f"{label}.text must be a nonempty string")
            if tok is None:
                tok = _load_tokenizer(tokenizer)
            try:
                prompt = tok.encode(row["text"]).ids
            except Exception as exc:
                raise ValueError(f"Cannot encode {label}.text: {exc}") from exc
        else:
            prompt = row["prompt"]
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"{label}.prompt must be a nonempty token array")
        if len(prompt) + cap - 1 > limit:
            raise ValueError(f"{label} exceeds max_position_embeddings={limit}")
        for j, token in enumerate(prompt):
            _uint(token, f"{label}.prompt[{j}]", high=vocab - 1)
        requests.append(dict(id=rid, arrival_epoch=arrival, prompt=prompt,
                             max_new_tokens=cap, eos_token=eos))
    return sorted(requests, key=lambda request: request["arrival_epoch"])


def decode_tokens(tokenizer: Path, ids: list[int]) -> str:
    """Decode generated token IDs using the local tokenizer's decoder."""
    if not isinstance(ids, list):
        raise ValueError("Expected a list of generated token IDs")
    for i, token in enumerate(ids):
        _uint(token, f"ids[{i}]", high=_MAX - 1)
    tok = _load_tokenizer(tokenizer)
    try:
        return tok.decode(ids)
    except Exception as exc:
        raise ValueError(f"Cannot decode generated token IDs: {exc}") from exc
