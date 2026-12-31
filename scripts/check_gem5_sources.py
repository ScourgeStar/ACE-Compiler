"""Reconstruct touched files in a temporary directory and compare to the O3 source tree."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

BASE = "9d368896ce119c17e1289dcbb18f33624724b843"
REPO = Path(__file__).resolve().parents[1]


def verify(gem5, *, coopt=False):
    patches = sorted((REPO/"third_party/gem5-patches").glob("00*.patch"))
    if [p.name[:4] for p in patches] != [f"{n:04d}" for n in range(1, 19)]:
        raise ValueError("expected exactly one patch per step, 0001 through 0018")
    if coopt:
        patches.append(REPO / "experiments/p94/0019-arch-cpu-mem-p94-microarch-coopt.patch")
    paths = set()
    for patch in patches:
        entries = subprocess.check_output(["git", "apply", "--numstat", "-z", patch], cwd=REPO)
        names = [row.split("\t", 2)[2] for row in entries.decode().split("\0") if row]
        if not names:
            raise ValueError(f"unexpected patch format in {patch.name}")
        paths.update(names)
    def git(*args):
        return subprocess.check_output(["git", "-C", gem5, *args])
    present = git("ls-tree", "-r", "--name-only", BASE, "--", *sorted(paths)).decode().splitlines()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in present:
            file = work/name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(git("show", f"{BASE}:{name}"))
        for patch in patches:
            subprocess.run(["git", "apply", "--whitespace=nowarn", patch], check=True, cwd=work)
        rebuilt = {p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()}
        if rebuilt != paths:
            raise ValueError("patch paths differ from reconstructed files")
        different = [name for name in sorted(paths) if
                     not (gem5/name).is_file() or (gem5/name).read_bytes() != (work/name).read_bytes()]
        if different:
            raise ValueError(f"simulator sources differ in {different}")
    print(f"Reconstructed {len(paths)} gem5 source files from {BASE[:12]} and {len(patches)} patches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gem5", type=Path, default=REPO.parent/"gem5")
    parser.add_argument("--coopt", action="store_true",
                        help="Also reconstruct the O3 front end, L2, rank telemetry and QoS patch 0019")
    args = parser.parse_args()
    verify(args.gem5.resolve(), coopt=args.coopt)
