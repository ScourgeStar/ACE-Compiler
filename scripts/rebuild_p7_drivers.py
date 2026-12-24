"""Rebuild the four historical P7 two-layer guests without touching old runs."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
P7 = "7eb2d8151a9a0a89b3eda8e8d4ef9d3f4504cc53"
OPT = Path("build/ace-framework/tools/ace-opt/ace-opt")


def rebuild():
    archive = ROOT/"experiments/placement/p71_pairs.json"
    if not (ROOT/OPT).is_file():
        raise SystemExit("build ace-opt and source scripts/framework_env.sh first")
    # The frozen launcher resolves gem5 relative to the checkout's parent.
    with TemporaryDirectory(prefix="ace-p7-rebuild-", dir=ROOT.parent) as tmp:
        dest = Path(tmp)
        subprocess.run(["git", "archive", "-o", dest/"source.tar", P7], cwd=ROOT, check=True)
        subprocess.run(["tar", "-xf", "source.tar"], cwd=dest, check=True)
        (dest/OPT).parent.mkdir(parents=True)
        (dest/OPT).symlink_to(ROOT/OPT)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [str(dest/"python"), str(dest/"experiments/placement"), os.getenv("PYTHONPATH", "")]))
        subprocess.run([sys.executable, "-B", "-c", BUILD, archive], cwd=dest, env=env, check=True)


BUILD = """
from pathlib import Path
import sys
import bench_p6_7b as b
report = b.read(Path(sys.argv[1]))
src = Path("experiments/placement").resolve()
exp = b.cache.experiment(Path("build"), "current", src/"bench_p7_contention.py",
                         [src/"qwen7b_tp_driver.c"], fresh=True)
tools = b.read(exp/"provenance.json")["tools"]
if not all(s["tools"] == tools for s in report["raw"]["sources"].values()):
    raise SystemExit("P7 toolchain mismatch")
cfg = exp/"config.json"
b.write(cfg, b.QWEN7B_2L_CFG)
b.build_drivers(exp, cfg, report["elf"])
for name, expected in report["elf"].items():
    actual = b.digest(exp/("bundle_"+name)/"qwen7b-tp-gem5")
    print(name, actual, flush=True)
    if actual != expected:
        raise SystemExit(f"rebuilt {name} differs from P7")
"""


if __name__ == "__main__":
    rebuild()
