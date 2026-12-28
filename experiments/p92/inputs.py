"""Deterministic nonzero SDE workloads, separate from transfer timing."""
import argparse
from pathlib import Path

from ace_compiler.framework import ROOT, read, write


def requests(lengths, generation):
    return [dict(id=i+1, prompt=[(j*stride + offset) % 256 for j in range(n)], max_new_tokens=g)
            for i, (n, g, stride, offset) in enumerate(zip(lengths, generation, (17, 23, 29),
                                                            (3, 7, 11), strict=True))]


def generate(out):
    out.mkdir(parents=True)
    cfg = read(ROOT/"models/qwen2.5-7b.json")
    cfg.update(num_hidden_layers=1, model_name="Qwen2.5-7B-1L-NonZero-E0", vocab_size=256,
               max_position_embeddings=512)
    write(out/"7b_1l.json", cfg)
    write(out/"7b_reqs.json", requests((13, 17, 33), (2, 2, 1)))
    # The last request ends after two full chunks and a one-row tail. Both
    # older requests are available for its third chunk and drain one epoch later.
    mixed = requests((13, 17, 129), (6, 5, 1))
    write(out/"switch.json", mixed)
    write(out/"switch_arrivals.json", [dict(r, arrival_ns=0) for r in mixed] +
          [dict(id=4, prompt=[19], max_new_tokens=1, arrival_ns=0, cancel_ns=0)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    generate(ap.parse_args().out)
