"""DDR5 addressed GEMV calibration sweep on the lab gem5 O3 config."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEM5 = ROOT.parent / "gem5/build/X86/gem5.fast"
SE = ROOT / "experiments/exp2_pipeline_modes/se_exp2_pipeline_o3.py"
SOURCES = (ROOT / "runtime/ace_doorbell.c", ROOT / "runtime/ace_addressed_pim.c", HERE / "gemv.c")


@dataclass(frozen=True)
class Case:
    name: str
    k: int
    n: int
    offset: int = 1048576
    lanes: int = 16
    stage_ns: int = 1
    bw: int = 4
    gflops: int = 128


CASES = [
    Case("tiny", 128, 128),
    Case("tiny_split", 128, 128, offset=1048576 + (240 << 10)),
    Case("qwen05_k", 896, 128),
    Case("qwen05_q", 896, 896),
    Case("qwen7_k", 3584, 512),
    Case("qwen7_k_bw2", 3584, 512, bw=2),
    Case("qwen7_k_flop32", 3584, 512, gflops=32),
    Case("qwen7_k_reduce", 3584, 512, lanes=8, stage_ns=20),
    Case("qwen7_q", 3584, 3584),
    Case("qwen7_gate", 3584, 18944),
    Case("qwen7_down", 18944, 3584),
]


def digest(file):
    with file.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=GEM5)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    out, simulator = args.out.resolve(), args.simulator.resolve()
    out.mkdir(parents=True)
    binary = out / "gemv"
    subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-static", "-no-pie", "-O2", "-DACE_GEM5_DOORBELL",
                    "-DACE_DOORBELL_VA=137438953472ULL", "-I", ROOT / "include",
                    *SOURCES, "-o", binary], check=True)
    provenance = {f.name: digest(f) for f in (simulator, binary, SE, *SOURCES, Path(__file__))}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")

    def execute(case):
        cmd = [simulator, "-d", out / case.name, SE, "--addressed-pim", "--pim-detail",
               "--wide-pim", "--wide-mmio", "--pim-window-bytes=268435456",
               f"--pim-bw-mult={case.bw}", f"--pim-gflops-per-rank={case.gflops}",
               f"--pim-reduction-lanes={case.lanes}", f"--pim-reduction-stage={case.stage_ns}ns",
               binary, str(case.k), str(case.n), str(case.offset)]
        with (out / f"{case.name}.log").open("x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        print("completed", case.name, flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(execute, CASES))
    from verify import verify
    verify(out, CASES)


if __name__ == "__main__":
    main()
