"""Check historical P5/P6 source identities separately from current replay results.

Use the integrated P6.1 revision containing both original archives. Read
source as data only. All analytical replay still uses the current tree.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
REV = "1ed41e5b9a1c161b4cebaedf234581c646dcc616"
REPLAY = "tools/ace-run/replay.c"


def archived_source(path):
    result = subprocess.run(["git", "-C", ROOT, "show", f"{REV}:{path}"], capture_output=True)
    if result.returncode:
        raise ValueError(f"Historical checks need commit {REV} in the local Git history ({path})")
    return result.stdout.decode("utf-8").replace("\r\n", "\n")


def p5_planning_hash():
    """Reconstruct inspect.getsource for the original nine functions in order."""
    parts = []
    for module, names in (
        ("deployment", ("slot_capacity", "_reservation", "_layout", "_fits")),
        ("framework", ("prepare_batch", "memory_layout")),
        ("prefill", ("grid_layout", "tensor_plan")),
        ("placement", ("plan_placement",)),
    ):
        source = archived_source(f"python/ace_compiler/{module}.py")
        lines = source.splitlines(keepends=True)
        funcs = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        for name in names:
            node = funcs[name]
            parts.extend(lines[node.lineno - 1:node.end_lineno])
    return hashlib.sha256("".join(parts).encode()).hexdigest()


def p6_input(path):
    if path == REPLAY:
        return archived_source(path).encode()
    return (ROOT / path).read_text(encoding="utf-8").encode()


def check(stage):
    """Keep the archived source check and compare every computed result field."""
    import p6_qwen7b_service_eval as p6

    if stage == "p5":
        old = p6.read(p6.HERE / "p5_trace_tuning.json")
        live = p6.p5.experiment()
        original = old["sources_sha256"].pop("planning")
        current = live["sources_sha256"].pop("planning")
        expected = p5_planning_hash()
    else:
        old = p6.read(p6.ARCHIVE)
        live = json.loads(json.dumps(p6.evaluate(), allow_nan=False))
        original = old["meta"]["sha256_lf"].pop(REPLAY)
        current = live["meta"]["sha256_lf"].pop(REPLAY)
        expected = hashlib.sha256(p6_input(REPLAY)).hexdigest()
    if original != expected or old != live:
        raise ValueError(f"{stage} historical source or current projection differs from archive")
    print(f"{stage} verified archived source {original}, live source {current}, all results equal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p5", "p6"))
    check(parser.parse_args().stage)
