"""P8.1-P0 non-zero synthetic weights 28-layer K4 production queue O3 numerical verification.

Builds the 28-layer H128 TP4/FFN8 shared-DDR PIM bundle (with non-zero synthetic
weights and PIM lm_head) and runs the 35-epoch 3-request K4 workload under gem5 O3
for both `basic` (pim_phase_aware=False) and `aware` (pim_phase_aware=True), verifying:
  - Bitwise identical outputs (logits, KV, tokens) across sde-cross, sde-serial,
    gem5-basic, and gem5-aware;
  - Independent NumPy oracle pass (oracle_hybrid.py, greedy match, max_abs < 1e-2);
  - Full gem5 device counter, MatrixOP, PIM MAC, KV visibility, and overlap checks.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from ace_compiler.framework import build, digest, read, run, write
from ace_compiler.graph import execution_from_result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="new output directory")
    ap.add_argument("--out", type=Path, required=True, help="summary JSON output path")
    opts = ap.parse_args()

    work = opts.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    bundle = work / "bundle"
    cfg = read(ROOT / "experiments/placement/p6_grid_config.json")
    cfg.update(model_name="P8-H128-28L-K4", num_hidden_layers=28, max_position_embeddings=256)
    write(work / "config.json", cfg)
    build(work / "config.json", None, bundle, fast_runtime=True, placement="shared",
          tail_tiles=True, tensor_parallel=4, ffn_tensor_parallel=8, pim_lm_head=True)

    requests = [
        dict(id=1, prompt=[(1 + i) % 64 for i in range(1)], max_new_tokens=23),
        dict(id=2, prompt=[(2 + i) % 64 for i in range(2)], max_new_tokens=16),
        dict(id=3, prompt=[(3 + i) % 64 for i in range(145)], max_new_tokens=1),
    ]
    req_path = work / "requests.json"
    write(req_path, requests)

    summary = {"model": cfg["model_name"], "work": str(work), "arms": {}}
    hashes = set()
    for label, aware in (("basic", False), ("aware", True)):
        arm_dir = work / label
        rep = run(bundle, req_path, arm_dir, slots=3, policy="cross", engine="gem5",
                  verify=True, decode_batch=2, prefill_slice_layers=4,
                  pim_detail=True, pim_quantum_divisor=8, pim_cacheable_io=True,
                  num_cores=9, private_l2=True, prefill_threads=8, decode_thread=True,
                  pim_phase_aware=aware, max_ticks=20_000_000_000_000)
        assert rep["verified"], f"{label} not verified"
        assert rep["checks"] == ["sde-cross", "sde-serial", "gem5-cross"]
        for mode in rep["checks"]:
            hashes.add(digest(arm_dir / mode / "actual.bin"))
        hashes.add(rep["output_sha256"])
        graph = execution_from_result(bundle, arm_dir / "result.json")
        oracle = read(arm_dir / "oracle.json")
        assert oracle["passed"] and oracle["greedy_match"]
        dev = rep["device"]
        ex = rep["execution"]
        roi_us = (dev["roi_end_tick"] - dev["roi_begin_tick"]) / 1e6
        summary["arms"][label] = {
            "checks": rep["checks"],
            "output_sha256": rep["output_sha256"],
            "roi_us": roi_us,
            "epochs": len(graph["epochs"]),
            "paired_steps": ex["paired_steps"],
            "decode_steps": ex["decode_steps"],
            "commands": ex["commands"],
            "pim_gate_windows": ex["pim_gate_windows"],
            "pim_gate_wait_us": ex.get("pim_gate_wait_ticks", 0) / 1e6,
            "matrix_ops": dev["matrix_ops"],
            "pim_macs": dev["pim_macs"],
            "max_abs_logits": oracle["max_abs_logits"],
            "max_abs_kv": oracle["max_abs_kv"],
            "greedy_match": oracle["greedy_match"],
            "tokens": [r["token_ids"] for r in rep["requests"]],
        }
        print(f"O3 28L K4 {label}: roi_us={roi_us:.3f} sha={rep['output_sha256'][:12]} "
              f"gate_windows={ex['pim_gate_windows']} gate_wait_us={ex.get('pim_gate_wait_ticks', 0)/1e6:.3f} "
              f"max_abs_logits={oracle['max_abs_logits']:.3e} max_abs_kv={oracle['max_abs_kv']:.3e}",
              flush=True)

    assert len(hashes) == 1, f"Output SHA mismatch across modes: {hashes}"
    summary["all_modes_bitwise_equal"] = True
    summary["output_sha256"] = next(iter(hashes))
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("ALL 28L K4 O3 NUMERICAL CHECKS PASSED:", summary["output_sha256"], flush=True)


if __name__ == "__main__":
    main()
