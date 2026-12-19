"""Exercise mixed replicas, odd depth and a 65-row prompt with GQA."""
import argparse
from pathlib import Path
from train import ROOT, SIM, TICKS
from ace_compiler.framework import build, read, run, require, write
from ace_compiler.graph import execution_from_result

def check(out, sim):
    out.mkdir(parents=True)
    cfg = read(ROOT/"models/llama-tiny-cross.json")
    cfg.update(num_hidden_layers=3, model_name="Llama-3Layer-Placement")
    batch = [dict(id=1, prompt=[19, 4], max_new_tokens=3),
             dict(id=2, prompt=list(range(65)), max_new_tokens=2)]
    write(out/"cfg.json", cfg)
    write(out/"batch.json", batch)
    build(out/"cfg.json", None, out/"model", placement="selective", replica_budget_bytes=163840,
          benefits=[[0,0,0,0,3,0,0], [4,0,0,0,0,0,0], [0,0,0,7,0,0,0]])
    report = run(out/"model", out/"batch.json", out/"gate", engine="gem5", verify=True,
                 slots=2, policy="cross", pim_detail=True, simulator=sim, max_ticks=TICKS)
    graph = execution_from_result(out/"model", out/"gate/result.json")
    require(report["memory"]["replica_masks"] == [16, 1, 8] and report["execution"]["chunks"] == 3,
            "mixed replicas or tail chunk not exercised")
    order = graph["epochs"][1]["layer_order"]
    require([(row["prefill"], row["decode"], row["pim_mask"]) for row in order] ==
            [(None,0,3),(0,1,12),(1,2,3),(2,None,0)], "bad layer pairing")
    write(out/"odd.json", dict(config=cfg, batch=batch, layer_order=order, result=report))
    print("PASS odd depth, mixed replicas, 65-row prompt", report["output_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=SIM)
    args = parser.parse_args()
    check(args.out.resolve(), args.simulator.resolve())
