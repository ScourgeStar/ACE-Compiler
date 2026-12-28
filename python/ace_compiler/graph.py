"""Read the compiler's symbolic execution DAG and instantiate request-local edges."""

from functools import lru_cache
import json
from pathlib import Path
import re


@lru_cache(maxsize=1)
def _schema():
    """Check ABI names and predecessor sets against the runtime's definition."""
    text = (Path(__file__).resolve().parents[2] / "include/ace/Runtime/ace_graph.def").read_text()
    nodes, rules = [], []
    for line in text.splitlines():
        if line.startswith("ACE_NODE("):
            op, scope, engine, mask = map(str.strip, line[9:-1].split(","))
            deps = re.findall(r"D\((\w+)\)", mask)
            if not set(deps) <= {n["op"] for n in nodes}:
                raise ValueError(f"forward dependency in local graph at {op}")
            nodes.append(dict(op=op, scope=scope, engine=engine,
                              deps=[n["op"] for n in nodes if n["op"] in deps]))
        elif line.startswith("ACE_RULE("):
            rule, src, dst = map(str.strip, line[9:-1].split(","))
            rules.append(dict(rule=rule, src=src, dst=dst))
    return nodes, rules


def _validate(graph, layers, heads, chunk):
    nodes, rules = _schema()
    if (not isinstance(graph, dict) or graph.get("nodes") != nodes or graph.get("rules") != rules
            or graph.get("version") != 1 or graph.get("layers") != layers
            or graph.get("heads") != heads or graph.get("chunk") != chunk
            or any(type(n) is not int or n <= 0 for n in (layers, heads, chunk))
            or any(type(graph.get(k)) is not int for k in ("version", "layers", "heads", "chunk"))):
        raise ValueError("invalid execution graph shape, placement or dependency")


def read_graph(cfg, text, chunk):
    def attr(name, pattern):
        values = re.findall(r"\bace\.graph_" + name + r"\s*=\s*" + pattern, text)
        if len(values) != 1:
            raise ValueError(f"expected one ace.graph_{name} attribute")
        return values[0]

    layers, heads, width = map(int, attr("shape", r"array<i64:\s*([^>]+)>").split(","))
    nodes, rules = [], []
    for item in json.loads(attr("nodes", r"(\[[^\]]*\])")):
        if not isinstance(item, str):
            raise ValueError("invalid graph node")
        op, scope, engine, value = item.split(":")
        mask = int(value)
        if mask < 0 or mask >> len(nodes):
            raise ValueError(f"invalid predecessor mask for {op}")
        deps = [n["op"] for i, n in enumerate(nodes) if mask & (1 << i)]
        nodes.append(dict(op=op, scope=scope, engine=engine, deps=deps))
    for item in json.loads(attr("rules", r"(\[[^\]]*\])")):
        if not isinstance(item, str):
            raise ValueError("invalid graph rule")
        rule, src, dst = item.split(":")
        rules.append(dict(rule=rule, src=src, dst=dst))
    graph = dict(version=1, layers=layers, heads=heads, chunk=width, nodes=nodes, rules=rules)
    _validate(graph, cfg["num_hidden_layers"], cfg["num_attention_heads"], chunk)
    return graph


def graph_header(graph):
    ids = {n["op"]: i for i, n in enumerate(graph["nodes"])}
    lines = ['#include "ace/Runtime/ace_graph.h"',
             "static const ace_graph_template_t ace_program_graph = {",
             f"    {graph['layers']}, {graph['heads']}, {graph['chunk']}, {{"]
    for n in graph["nodes"]:
        mask = sum(1 << ids[op] for op in n["deps"])
        lines.append(f"        {{ACE_G_{n['op']}, ACE_SCOPE_{n['scope']}, "
                     f"ACE_ENGINE_{n['engine']}, UINT64_C({mask})}},")
    lines.append("    }, {")
    for r in graph["rules"]:
        lines.append(f"        {{ACE_RULE_{r['rule']}, ACE_G_{r['src']}, ACE_G_{r['dst']}}},")
    return lines + ["    }", "};"]


def expand_graph(plan, request_id, prompt_len, generated, *, cancelled=False, prefilled=None,
                 partial_layers=0):
    """Instantiate a realized prefix. Generated includes the first sample.

    For a cancellation before any sample, prefilled is the committed prefix
    (zero for a queued request). partial_layers counts the executed layers
    of the next unfinished block. A slot may be reused only after release.
    """
    graph = plan.get("graph")
    layers, chunk = plan["layers"], plan["chunk_m"]
    heads, rem = divmod(plan["decode_commands_per_layer"] - 7, 2)
    _validate(graph, layers, heads, chunk)
    if prefilled is None:
        prefilled = prompt_len if generated else 0
    if (rem or type(cancelled) is not bool
            or type(partial_layers) is not int or not 0 <= partial_layers < layers
            or (partial_layers and (generated or not cancelled))
            or any(type(i) is not int for i in (request_id, prompt_len, generated, prefilled))
            or not 0 < request_id < 2**32 or not 0 < prompt_len < 2**32 or generated < 0
            or prompt_len + generated - 1 >= 2**32
            or (generated and prefilled != prompt_len)
            or (not generated and (not cancelled or not 0 <= prefilled < prompt_len or prefilled % chunk))):
        raise ValueError("invalid request or committed prefix for graph expansion")

    nodes, last, scopes = [], {}, {}
    for n in graph["nodes"]:
        scopes.setdefault(n["scope"], []).append(n)
    rules = {r["rule"]: r for r in graph["rules"]}

    def emit(scope, *, layer=None, block=None, step=None, head=None, edges=(), ops=None):
        for n in scopes[scope]:
            op = n["op"]
            if ops is not None and op not in ops:
                continue
            deps = {last[name] for name in n["deps"]}
            for rule, pred in edges:
                edge = rules[rule]
                if edge["dst"] == op:
                    if nodes[pred]["op"] != edge["src"]:
                        raise ValueError(f"incorrect source for {rule}")
                    deps.add(pred)
            last[op] = len(nodes)
            engine = n["engine"]
            if op == "LM_HEAD" and plan.get("lm_head", {}).get("engine") == "PIM":
                engine = "PIM"
            if engine == "PIM" and plan.get("placement", {}).get("policy") in ("cpu", "cpu_ace"):
                engine = "HOST"
            nodes.append(dict(id=len(nodes), op=op, engine=engine, request=request_id,
                              layer=layer, chunk=block, step=step, head=head, deps=sorted(deps)))

    prefix, outputs, visible = {}, {}, {}
    complete = (prefilled + chunk - 1)//chunk
    for block in range(complete + bool(partial_layers)):
        emit("CHUNK", block=block, edges=[("NEXT_CHUNK", last["P_DOWN"])] if block else [])
        for layer in range(layers if block < complete else partial_layers):
            edges = [("NEXT_P_LAYER", last["P_DOWN"])] if layer else []
            if block:
                edges.append(("PREV_PREFIX", prefix[layer]))
            emit("P_LAYER", layer=layer, block=block, edges=edges)
            prefix[layer], outputs[layer] = last["P_ATTN"], last["P_DOWN"]
    if generated:
        for layer in range(layers):
            last["P_DOWN"] = outputs[layer]
            emit("P_COMMIT", layer=layer, block=block, edges=[("FINAL_CHUNK", outputs[layers-1])])
            visible[layer] = last["P_VISIBLE"]
        emit("OUTPUT", step=0, edges=[("ALL_PUBLISHED", node) for node in visible.values()])

    before = {n["op"] for n in scopes["D_LAYER"][:8]}
    after = {n["op"] for n in scopes["D_LAYER"]} - before
    for step in range(1, generated):
        emit("STEP", step=step, edges=[("NEXT_STEP", last["SAMPLE"])])
        for layer in range(layers):
            edges = [("PREV_STEP_KV" if step > 1 else "PROMPT_KV", visible[layer])]
            if layer:
                edges.append(("NEXT_D_LAYER", last["D_ADD"]))
            emit("D_LAYER", layer=layer, step=step, edges=edges, ops=before)
            visible[layer] = last["D_VISIBLE"]
            join = []
            for head in range(heads):
                emit("HEAD", layer=layer, step=step, head=head,
                     edges=[("NEXT_HEAD", last["D_PV"])] if head else [])
                join.append(("ALL_HEADS", last["D_PV"]))
            emit("D_LAYER", layer=layer, step=step, edges=join, ops=after)
        emit("OUTPUT", step=step, edges=[("DECODE_OUTPUT", last["D_ADD"])])
    if prefilled or partial_layers:
        if cancelled:
            emit("CANCEL", edges=[("SAMPLED_CANCEL", last["SAMPLE"])] if generated else
                 [("PARTIAL_CANCEL", last["P_DOWN"])])
            emit("RELEASE", edges=[("CANCEL_RELEASE", last["CANCEL"])])
        else:
            emit("RELEASE", edges=[("NORMAL_RELEASE", last["SAMPLE"])])
    return dict(request_id=request_id, prompt_len=prompt_len, generated=generated, cancelled=cancelled,
                prefilled=prefilled, count=len(nodes), nodes=nodes)


def expand_execution(plan, requests, report, *, bundle=None):
    """Join request DAGs using the observed slots and epoch assignments.

    Node IDs follow admission order, not wall time. Data dependencies and slot
    reuse are edges. The scheduling barriers remain explicit in 'epochs'.
    """
    from itertools import zip_longest
    from .dispatch import decode_mask, phase_eligible, weight_mask, worker_windows
    from .framework import audit_execution, require, ring_command_count, serial_epoch
    from .prefill import execution_grid
    from .replay import _audit
    from .tensor_schedule import dispatched_projections, projection_layout

    outputs, stats, layout = report["requests"], report["execution"], report["memory"]
    auto = plan.get("tensor_auto_plan") if "tensor_lowering" in plan else None
    kernel_table = {}
    if "tensor" in plan:
        tp = plan["tensor"]["degree"]
        require(layout.get("tensor_parallel") == tp and layout.get("tail_tiles")
                and layout.get("ffn_tensor_parallel", tp) == plan["tensor"].get("ffn_degree", tp)
                and layout.get("partial_bytes") == plan["tensor"]["partial_bytes"]
                and layout.get("prefill_threads") in (tp, 2*tp, 4*tp)
                and layout["prefill_threads"] % plan["tensor"].get("ffn_degree", tp) == 0
                and layout["prefill_threads"] <= 8, "inconsistent tensor execution grid")
    mode_code = {"cross": 0, "serial": 1, "adaptive": 2}[report["policy"]]
    host = report["engine"] == "host"
    ids = [r["id"] for r in requests]
    require(len(set(ids)) == len(ids) and [o["id"] for o in outputs] == ids,
            "missing, duplicate or reordered request")
    if "timed_events" in stats:
        # Reconstruct derived fields on copies. Do not silently repair a trace.
        checked, rows = dict(stats), [dict(o) for o in outputs]
        _audit(requests, rows, stats["timed_events"], checked, plan, layout, mode_code, host,
               bundle=bundle)
        require(checked == stats and rows == outputs, "inconsistent timed trace")
    else:
        audit_execution(stats, requests, outputs, plan, layout, mode_code, host, bundle=bundle)

    pre, dec = ({rid: [] for rid in ids} for _ in range(2))
    pre_rows = dict.fromkeys(ids, 0)
    dec_steps = dict.fromkeys(ids, 0)
    epochs, nodes, releases, reuse = [], [], {}, []
    ranges = stats.get("layer_ranges")
    for index, ((epoch, rid, _, size), batch) in enumerate(
            zip(stats["events"], stats["decode_batches"], strict=True)):
        begin, end = ranges[index] if ranges is not None else (0, plan["layers"] if rid else 0)
        if rid:
            if not begin:
                pre[rid].append([])
            pre[rid][-1].extend([epoch] * (end-begin))
        for decoder in batch:
            dec[decoder].append(epoch)
        record = dict(epoch=epoch, prefill=rid, rows=size, decodes=batch)
        choice = stats["joint"][index] if "joint" in stats else None
        if choice:
            from .joint import KERNELS, MODES
            record["joint"] = dict(kernel=KERNELS[choice["dispatched"]] if rid else None,
                                   mode=MODES[choice["actual_mode"]], profile=choice["profile"],
                                   feasible=bool(choice["selected"]["feasible"]),
                                   fallback=bool(choice["fallback"]))
        if "decode_micro_batch" in plan:
            width = plan["decode_micro_batch"]
            record["decode_micro_batches"] = [batch[i:i+width] for i in range(0, len(batch), width)]
        if rid and layout.get("prefill_threads", 1) > 1:
            record["prefill_dispatch"] = execution_grid(layout, size, end-begin)
            if auto:
                grid = record["prefill_dispatch"]
                grid["projection_kernels"] = {}
                siblings = plan.get("compiler_plan", {}).get("prefill", {}).get(
                    "fusion", {}).get("sibling_shared_apack")
                suffix = "_tf" if choice and choice["dispatched"] == 0 else ""
                for name, _, p in dispatched_projections(auto, grid):
                    if siblings and name in ("k", "v", "up"):
                        continue
                    if siblings:
                        name = {"q": "qkv", "gate": "gate_up"}.get(name, name)
                    m = p["local_m"]
                    symbol = f"tensor_m{m}{suffix}_{name}_proj"
                    grid["projection_kernels"][name] = symbol
                    if symbol not in kernel_table:
                        if siblings:
                            variant = plan["joint_prefill"]["tf_plan"] if suffix else plan
                            # Profiles use the compiled worker grid. Get the descriptor
                            # by local M, independent of this launch's padded row count.
                            desc = next((st["projections"][name]
                                         for b in variant["stage_profile"]["buckets"]
                                         for st in b["stages"].values()
                                         if name in st.get("projections", {}) and
                                         st["projections"][name]["shape_m"] == m), None)
                            if desc is None and name not in ("qkv", "gate_up"):
                                desc = projection_layout(p)
                            if desc is None:
                                from .tensor_schedule import _sibling_layout
                                widths = [auto["by_local_m"][str(m)][n]["local_n"]
                                          for n in (("q", "k", "v") if name == "qkv"
                                                    else ("gate", "up"))]
                                desc, _ = _sibling_layout(m, name, widths, p["local_k"], auto)
                            kernel_table[symbol] = dict(desc, func=symbol,
                                                       apack_stride_bytes=64 * p["a_pack_cols"])
                        else:
                            kernel_table[symbol] = dict(projection_layout(p),
                                                        apack_stride_bytes=64 * p["a_pack_cols"])
        if (auto and batch and layout.get("fast_runtime")
                and plan.get("placement", {}).get("policy") == "shared"):
            # The optional output head is separate from the seven projections and attention.
            commands = ring_command_count(plan, layout, [batch], 0) - int(bool(plan.get("lm_head")))
            record["decode_dispatch"] = dict(engine="DIMM-PIM", body_commands=commands)
        if ranges is not None:
            record.update(layer_begin=begin, layer_end=end)
        if "placement" in plan or (plan.get("dispatch_version") and layout.get("decode_thread")):
            # A launch barrier bounds a worker window. Flattening layers for
            # display does not imply lockstep execution within that window.
            layers = list(range(plan["layers"]))
            dedicated = bool(layout.get("decode_thread"))
            do_serial = (choice["actual_mode"] == 0 if choice else
                         serial_epoch(plan, mode_code, begin, size, batch,
                                      sum(pre_rows[d] + dec_steps[d] + 1 for d in batch),
                                      decode_thread=dedicated, end=end))
            if do_serial:
                order = ([(None, l) for l in layers] if batch else [])
                order += [(l, None) for l in range(begin, end)]
            elif dedicated and (plan.get("dispatch_version") or
                                "min_kv_for_cross_dedicated" in plan.get("adaptive_policy", {})):
                order = []
                record["dispatch_windows"] = []
                record["dispatch_verified"] = bool(plan.get("dispatch_version"))
                for p, pe, d, de in worker_windows(plan, begin, end):
                    record["dispatch_windows"].append(dict(
                        prefill=[p, pe], decode=[d, de],
                        prefill_masks=[weight_mask(plan, i) for i in range(p, pe)],
                        pim_masks=[decode_mask(plan, i) for i in range(d, de)]))
                    if choice:
                        record["dispatch_windows"][-1]["pim_gate"] = choice["actual_mode"] == 2
                    elif "pim_phase_aware" in layout:
                        record["dispatch_windows"][-1]["pim_gate"] = (
                            layout["pim_phase_aware"] and p < pe and d < de
                            and phase_eligible(plan, pre_rows[rid], len(batch)))
                    order.extend(zip_longest(range(p, pe), range(d, de)))
            else:
                offset = begin + plan["layer_skew"] if plan["layer_skew"] else 0
                order = list(zip_longest([None] * offset + list(range(begin, end)), layers))
            replicas = plan["placement"]["masks"] if "placement" in plan else [127] * plan["layers"]
            record["layer_order"] = [
                dict(prefill=p, decode=d, replica_mask=replicas[p] if p is not None else 0,
                     pim_mask=decode_mask(plan, d) if d is not None else 0)
                for p, d in order]
        if rid and end == plan["layers"]:
            pre_rows[rid] += size
        for decoder in batch:
            dec_steps[decoder] += 1
        epochs.append(record)
    for r, o, slot in zip(requests, outputs, stats["slots"], strict=True):
        rid = r["id"]
        cancelled = o["finish_reason"] == "cancelled"
        partial = len(pre[rid][-1]) % plan["layers"] if pre[rid] else 0
        graph = expand_graph(plan, rid, len(r["prompt"]), len(o["token_ids"]),
                             cancelled=cancelled, prefilled=o.get("prefilled"), partial_layers=partial)
        if slot is None:
            require(not graph["nodes"], "waiting cancellation executed operators")
            continue
        base = len(nodes)
        if slot in releases:
            previous = releases[slot]
            reuse.append(dict(rule="SLOT_REUSE", slot=slot, src=previous, dst=base))
        for n in graph["nodes"]:
            if n["op"] in ("CANCEL", "RELEASE") and cancelled:
                # This is a boundary action, potentially after the last epoch.
                epoch = None
                n["boundary_ns"] = o["finish_ns"]
            elif n["op"] == "RELEASE":
                epoch = nodes[-1]["epoch"]
            elif n["chunk"] is not None:
                block = pre[rid][n["chunk"]]
                if n["op"] in ("P_PUBLISH", "P_VISIBLE"):
                    epoch = block[-1]
                else:
                    epoch = block[n["layer"] or 0]
            elif n["step"] == 0:
                epoch = pre[rid][-1][-1]
            else:
                epoch = dec[rid][n["step"]-1]
            deps = [base+dep for dep in n["deps"]]
            if n["id"] == 0 and slot in releases:
                deps.append(releases[slot])
            nodes.append(dict(n, id=len(nodes), epoch=epoch, slot=slot, deps=deps))
        releases[slot] = len(nodes)-1
    require(len(nodes) == stats["graph_events"], "compiled and executed graph sizes differ")
    graph = dict(policy=report["policy"], engine=report["engine"], count=len(nodes),
                 epochs=epochs, slot_reuse=reuse, nodes=nodes)
    if auto:
        graph["tensor_dispatch"] = dict(source="verified_plan_and_observed_grid",
                                        prefill_threads=layout["prefill_threads"],
                                        profile_threads=plan["tensor_lowering"]["profile_threads"],
                                        kernels=kernel_table)
    return graph


def execution_from_result(bundle, path):
    from .framework import digest, open_bundle, read, require

    _, plan, _ = open_bundle(bundle)
    report = read(path)
    workload = path.with_name("requests.json")
    require("graph" in plan and report["bundle_sha256"] == digest(bundle / "manifest.json")
            and report["requests_sha256"] == digest(workload), "graph input or bundle mismatch")
    graph = expand_execution(plan, read(workload), report, bundle=bundle)
    graph.update(bundle_sha256=report["bundle_sha256"], result_sha256=digest(path))
    return graph
