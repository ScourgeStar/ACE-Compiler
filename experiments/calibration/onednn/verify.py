"""Check the complete output using an integer oracle and one dynamic SDE block."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

M, K, N = 64, 3584, 512


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(out, archive):
    record, = [s for s in (out/"guest.log").read_text().splitlines() if s.startswith("DNNL ")]
    _, version, isa, impl, reorder, threads = record.split()
    if not (version.startswith("3.14.") and isa == "cpu_isa_avx10_2_ace"
            and impl.endswith(":avx10_2_ace") and threads == "1"):
        raise ValueError("unexpected implementation or thread count")

    # Input values repeat every 13 rows and 17 columns. Compute all distinct
    # integer numerators independently, then compare every row-major byte.
    table = [[sum(((m*7+k*3) % 13-6)*((n*5+k*11) % 17-8)
                  for k in range(K)) for n in range(17)] for m in range(13)]
    reference = b"".join(struct.pack("<f", table[m % 13][n % 17]/256)
                         for m in range(M) for n in range(N))
    raw = (out/"output.bin").read_bytes()
    if raw != reference:
        raise ValueError("FP32 output differs from exact integer reference")

    mix = (out/"roi.mix").read_text()
    (tid, body), = re.findall(r"^# EMIT_DYNAMIC_STATS FOR TID (\d+)(.*?)^# END_DYNAMIC_STATS",
                              mix, re.M | re.S)
    if tid != "0" or mix.count("# Starting tid ") != 1:
        raise ValueError("expected a single SDE thread")
    counts = {k: int(v) for k, v in re.findall(r"^(\S+)\s+(\d+)$", body, re.M)}
    if counts["TOP2BF16PS"] * 512 != M*K*N or counts["*total"] < counts["TOP2BF16PS"]:
        raise ValueError("ROI does not cover exactly one dense GEMM")
    keys = ("*total", "TOP2BF16PS", "LDTILECFG", "TILEZERO", "TILEMOVROW",
            "TILERELEASE", "VBROADCASTI32X4", "VMOVUPS", "VADDPS",
            "VPUNPCKHDQ", "VPUNPCKHQDQ", "VPUNPCKLDQ", "VPUNPCKLQDQ")
    return dict(onednn=version, isa=isa, implementation=impl, threads=int(threads),
                weight_reorder=bool(int(reorder)), m=M, k=K, n=N, dtype="BF16 x BF16 -> FP32",
                layout="row-major", bias=False, verified_elements=M*N, bit_mismatches=0,
                output_sha256=hashlib.sha256(raw).hexdigest(), archive_sha256=digest(archive),
                sde=re.search(r"SDE version: ([\d.]+)", mix).group(1),
                scope="SSC 111 to 222, second execute + wait",
                instruction_counts={k: counts.get(k, 0) for k in keys})


if __name__ == "__main__":
    directory, archive = map(Path, sys.argv[1:])
    report = check(directory, archive)
    (directory/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    print("PASS oneDNN", report["output_sha256"])
