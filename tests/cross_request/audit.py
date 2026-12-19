#!/usr/bin/env python3
"""Validate each result against the same independently generated reference."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import oracle

LENGTHS = (69, 69, 83)


def require(cond, message):
    if not cond:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def without_kv(data):
    """The timing guest writes identical headers, token IDs and logits only."""
    pos, result = 0, bytearray()
    for rid, length in enumerate(LENGTHS, 1):
        header = struct.unpack_from("<4I", data, pos)
        require(header == (rid, length, 3, length+2), f"bad request header {header}")
        prompt = struct.unpack_from(f"<{length}I", data, pos+16)
        require(prompt == tuple(1 if j == 0 else (17*j + (rid-1)*131 + j*j*3 + 7) % 2048
                                for j in range(length)), f"unexpected prompt {rid}")
        end = pos + 16 + (length + 3 + 3*oracle.VOCAB)*4
        result += data[pos:end]
        pos = end + oracle.LAYERS*2*(length+2)*oracle.KV*2
    require(pos == len(data), "truncated or trailing records")
    return result


def check_guest(g, plan, policy, timing):
    paired = policy == "plan" and plan["pipeline_mode"] == 1
    expected = dict(policy=policy, timing_only=int(timing), requests=3, chunks=6,
                    paired_steps=4 if paired else 0, prefill_publications=6,
                    plan_callbacks=84, pim_ch_mask=plan["pim_channel_mask"], gemv_completed=276)
    for key, val in expected.items():
        require(g[key] == val, f"{key} expected {val}, got {g[key]}")
    require(0 < g["arena_bytes"] <= 64 << 20, "invalid device arena")
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gem5", action="store_true")
    args = parser.parse_args()
    d = args.directory
    plan = json.loads((d / "plan.json").read_text())
    weights = d / "weights.bin"
    ref = d / "sde_plan.bin"
    data = ref.read_bytes()
    compact = without_kv(data)
    for policy in ("plan", "serial"):
        require((d / f"sde_{policy}.bin").read_bytes() == data, "SDE serial/plan mismatch")
        lines = (d / f"sde_{policy}.log").read_text().splitlines()
        [guest] = [json.loads(line[11:]) for line in lines if line.startswith("CROSS_JSON ")]
        check_guest(guest, plan, policy, False)
    checks = oracle.check(oracle.load_weights(weights), ref, 1e-2)
    require(checks["passed"], f"reference mismatch {checks}")
    result = dict(manifest=json.loads((d / "manifest.json").read_text()),
                  plan=plan, weights_sha256=digest(weights), numerical=checks,
                  full_sha256=digest(ref), timing_output_sha256=hashlib.sha256(compact).hexdigest(),
                  sde_serial_plan_identical=True)
    if args.gem5:
        import audit_gem5
        result.update(audit_gem5.compare(d, data, compact, plan, check_guest))
    out = d / ("results.json" if args.gem5 else "sde.json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"PASS {out} max errors logits={checks['max_abs_logits']} KV={checks['max_abs_kv']}")


if __name__ == "__main__":
    main()
