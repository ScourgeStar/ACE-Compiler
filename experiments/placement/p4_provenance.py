"""P4 experiment identities and completion receipts. Old directories are never deleted."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from uuid import uuid4

from ace_compiler.framework import GEM5, OPT, ROOT, SE, digest, read, write


BASE_REVISION = "605efb9b29ab72dafc8d7ae8e616d9f8b505b584"
BASE_OPT = "b95cef19221170e2dc678a412755d87d8825691c90cf8fdf6fa4805886f61b2f"
SOURCE_TREES = ("include", "lib", "python/ace_compiler", "runtime", "tools", "sim")


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def validate_suite(suite, revision, compiler, dirty):
    # 'baseline' names one archived compiler. A rebuild with a new toolchain is
    # a new experiment, for which --suite current is always available.
    if suite == "baseline" and (revision != BASE_REVISION or compiler != BASE_OPT or dirty):
        raise ValueError("historical baseline requires clean 605efb9 sources and the archived "
                         "ace-opt binary. Use --suite current for a new build")
    if suite == "opt" and (revision == BASE_REVISION or compiler == BASE_OPT):
        raise ValueError("baseline sources or compiler cannot be labelled optimized")


def experiment(out, suite, driver, inputs, *, fresh=False):
    driver = Path(driver).resolve()
    paths = [p for folder in SOURCE_TREES for p in (ROOT / folder).rglob("*")
             if p.is_file() and p.suffix in (".h", ".c", ".cpp", ".td", ".py", ".inc")]
    paths += [driver, Path(__file__).resolve(), *inputs]
    files = {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}
    tools = {"ace-opt": OPT, "gem5.fast": GEM5, "se": SE, "gcc": Path(shutil.which("gcc") or "gcc"),
             "mlir-translate": Path(os.environ["ACE_MLIR_TRANSLATE"]), "llc": Path(os.environ["ACE_LLC"])}
    hashes = {key: digest(path) for key, path in tools.items()}
    if (ROOT / ".git").exists():
        def git(*cmd):
            return subprocess.check_output(["git", "-C", ROOT, *cmd], text=True).strip()
        revision = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=all", "--", *SOURCE_TREES))
    else:
        revision, dirty = None, True
    validate_suite(suite, revision, hashes["ace-opt"], dirty)
    provenance = dict(version=1, suite=suite, revision=revision, dirty=dirty,
                      files=files, tools=hashes, runner=driver.name)
    if fresh:
        provenance["fresh"] = uuid4().hex
    root = out.resolve() / ("experiment-" + fingerprint(provenance)[:24])
    path = root / "provenance.json"
    if root.exists():
        if not path.is_file() or read(path) != provenance:
            raise ValueError(f"unverified experiment directory {root}. Use --fresh")
    else:
        root.mkdir(parents=True)
        write(path, provenance)
    return root


def _receipt(folder, inputs, files):
    return {"inputs": inputs, "sha256": {name: digest(folder / name) for name in files}}


def reuse(folder, inputs, files):
    """Require a fully written receipt and the same raw data on disk."""
    if not folder.exists():
        return False
    path = folder / "receipt.json"
    if (not path.is_file() or not all((folder / name).is_file() for name in files)
            or read(path) != _receipt(folder, inputs, files)):
        raise ValueError(f"incomplete or changed cache entry {folder}. Use --fresh")
    return True


def finish(folder, inputs, files):
    temporary = folder / ".receipt.tmp"
    write(temporary, _receipt(folder, inputs, files))
    temporary.replace(folder / "receipt.json")


def select(tasks, pattern):
    if pattern:
        regex = re.compile(pattern)
        tasks = [t for t in tasks if regex.fullmatch(t[1])]
    if not tasks:
        raise ValueError("no benchmark tag matched --only")
    if len({t[1] for t in tasks}) != len(tasks):
        raise ValueError("duplicate benchmark tag")
    return tasks


def result_path(root, name, tasks):
    """Selecting a subset must not overwrite the full suite (or another subset)."""
    return root / f"{name}-{fingerprint([t[1] for t in tasks])[:12]}.json"


def timing_counters(roi):
    """Require stats from all four channels of the P4 DDR5 profile."""
    def counters(name):
        pairs = re.findall(r"^board\.memory\.mem_ctrl(\d+)\.dram\." + name + r"\s+(\d+)", roi, re.M)
        if sorted(ch for ch, value in pairs) != ["0", "1", "2", "3"]:
            raise ValueError(f"expected four channel counters for {name}")
        return [int(value) for _, value in sorted(pairs)]
    misses = counters("pimRefreshDeadlineMisses")
    if any(misses):
        raise ValueError(f"DDR refresh deadline misses by channel {misses}")
    return dict(refresh_deadline_misses=sum(misses),
                max_quantum_ns=max(counters("pimMaxQuantumTicks")) / 1000)
