"""Physical-time arrival replay on the persistent inference engine."""
from pathlib import Path
import struct

from .dispatch import DispatchAudit, set_phase_policy
from .framework import (GEM5, MAX_TICKS, WIDE_DOORBELL, apply_head_layout, apply_tensor_l2, check_device, check_slice, digest,
                        graph_events, launch, open_bundle, prepare_batch, read, require,
                        serial_epoch, write)
from .requests import decode_tokens, normalize_requests
from .framework import resolve_launch, ring_command_count
from .prefill import apply_ffn_grid_layout, check_backend, set_attention_order


_NO_SLOT = (1 << 32) - 1
_NO_TIME = (1 << 64) - 1


def _distribution(values):
    """Nearest-rank percentiles. Keep empty distributions distinguishable from zero."""
    data = sorted(values)
    n = len(data)

    def percentile(p):
        return data[(p*n+99)//100-1] if n else None

    return dict(count=n, mean=sum(data)/n if n else None, p50=percentile(50),
                p95=percentile(95), p99=percentile(99), max=data[-1] if n else None)


def metrics(rows, elapsed_ns=None):
    """Measure completed-request latency and all emitted tokens over the observation window.

    All timestamps are nanoseconds from one monotonic origin. ITL pools successive
    gaps, whereas TPOT contributes one mean gap per multi-token completion.
    """
    elapsed = max((r["finish_ns"] for r in rows), default=0)
    if elapsed_ns is not None:
        require(elapsed_ns >= elapsed, "observation window ends before the last request")
        elapsed = elapsed_ns
    completed = [r for r in rows if r["finish_reason"] != "cancelled"]
    output = sum(len(r["token_ns"]) for r in rows)
    sequences = [r["token_ns"] for r in completed if len(r["token_ns"]) > 1]
    return dict(total=len(rows), admitted=sum(r["admitted_ns"] is not None for r in rows),
                completed=len(completed), cancelled=len(rows)-len(completed),
                output_tokens=output, elapsed_ns=elapsed,
                output_tokens_per_s=output*1e9/elapsed if elapsed else None,
                completed_per_s=len(completed)*1e9/elapsed if elapsed else None,
                queue_ns=_distribution(r["admitted_ns"]-r["arrival_ns"] for r in completed),
                ttft_ns=_distribution(r["token_ns"][0]-r["arrival_ns"] for r in completed),
                itl_ns=_distribution(b-a for s in sequences for a, b in zip(s, s[1:])),
                tpot_ns=_distribution((s[-1]-s[0])/(len(s)-1) for s in sequences),
                e2e_ns=_distribution(r["finish_ns"]-r["arrival_ns"] for r in completed))


def read_arrivals(path, cfg, tokenizer=None):
    rows = read(Path(path))
    require(isinstance(rows, list) and 1 <= len(rows) <= 65536,
            "expected a nonempty array of up to 65536 timed requests")
    deadlines = []
    for i, row in enumerate(rows):
        require(isinstance(row, dict) and "arrival_epoch" not in row,
                f"requests[{i}] needs arrival_ns, logical epochs are unsupported")
        arrival, cancel = row.pop("arrival_ns", None), row.pop("cancel_ns", None)
        require(type(arrival) is int and 0 <= arrival < _NO_TIME,
                f"requests[{i}].arrival_ns must be a nonnegative integer below {_NO_TIME}")
        require(cancel is None or type(cancel) is int and arrival <= cancel < _NO_TIME,
                f"requests[{i}].cancel_ns must be an integer at or after arrival_ns")
        deadlines.append((arrival, cancel))
    requests = normalize_requests(rows, cfg, tokenizer)
    for r, (arrival, cancel) in zip(requests, deadlines, strict=True):
        del r["arrival_epoch"]
        r.update(arrival_ns=arrival, cancel_ns=cancel)
    return sorted(requests, key=lambda r: r["arrival_ns"])


def _encode(path, requests, layout, serial):
    with path.open("xb") as f:
        f.write(struct.pack("<7IQ", 0x41434554, 1, layout["slots"], len(requests),
                            layout["capacity"], int(serial), layout["decode_batch"],
                            layout["window_bytes"]))
        for r in requests:
            prompt, eos, cancel = r["prompt"], r["eos_token"], r["cancel_ns"]
            f.write(struct.pack("<4I2Q", r["id"], len(prompt), r["max_new_tokens"],
                                _NO_SLOT if eos is None else eos, r["arrival_ns"],
                                _NO_TIME if cancel is None else cancel))
            f.write(struct.pack(f"<{len(prompt)}I", *prompt))


def _decode(path, requests, execution, layout, cfg, tokenizer):
    results, events = [], []
    with path.open("rb") as f:
        def unpack(fmt):
            record = struct.Struct("<" + fmt)
            data = f.read(record.size)
            require(len(data) == record.size, "incomplete replay record")
            return record.unpack(data)

        for r in requests:
            rid, slot, cancelled, n, admitted, finish = unpack("4I2Q")
            require(rid == r["id"] and cancelled <= 1 and n <= r["max_new_tokens"]
                    and (slot < layout["slots"] or slot == _NO_SLOT)
                    and (slot == _NO_SLOT) == (admitted == _NO_TIME), "invalid replay record")
            tokens, times = list(unpack(f"{n}I")), list(unpack(f"{n}Q"))
            eos = r["eos_token"]
            require(all(t < cfg["vocab_size"] for t in tokens) and eos not in tokens[:-1],
                    "invalid replay token sequence")
            reason = "cancelled" if cancelled else "eos" if n and tokens[-1] == eos else "length"
            result = dict(id=rid, arrival_ns=r["arrival_ns"], cancel_ns=r["cancel_ns"],
                          admitted_ns=None if admitted == _NO_TIME else admitted,
                          slot=None if slot == _NO_SLOT else slot,
                          token_ids=tokens, token_ns=times, first_token_ns=times[0] if n else None,
                          finish_ns=finish, finish_reason=reason,
                          valid_kv=len(r["prompt"])+n-1 if n else 0)
            if tokenizer:
                result["text"] = decode_tokens(tokenizer, tokens) if tokens else ""
            results.append(result)
        for _ in range(execution["epochs"]):
            epoch, start, end, prefill, chunk, n = unpack("3Q3I")
            require(n <= layout["decode_batch"], "oversized replay Decode batch")
            interval = {}
            if layout.get("prefill_slice_layers"):
                begin, stop = unpack("2I")
                interval = dict(layer_begin=begin, layer_end=stop)
            events.append(dict(epoch=epoch, start_ns=start, end_ns=end, prefill=prefill,
                               chunk=chunk, decodes=list(unpack(f"{n}I")), **interval))
        require(not f.read(1), "trailing replay data")
    return results, events


def _audit(requests, results, events, execution, plan, layout, serial, host, *, bundle=None):
    """Reconstruct eligible work from the physical clock at each admission boundary."""
    inputs = {r["id"]: r for r in requests}
    outputs = {r["id"]: r for r in results}
    deadlines = sorted((r["cancel_ns"], r["id"]) for r in requests if r["cancel_ns"] is not None)
    next_request = next_cancel = current = cursor = previous = 0
    prefilled, generated = dict.fromkeys(inputs, 0), dict.fromkeys(inputs, 0)
    active, done = {}, set()
    chunks = steps = paired = paired_decodes = peak = admitted = cancelled = 0
    slots = layout["slots"]
    elapsed = execution["elapsed_ns"]
    layers = plan["layers"]
    begin = executed = 0
    dispatch = DispatchAudit(plan, layout)
    from .joint import JointAudit
    from .corun_joint import CorunAudit
    joint = JointAudit(bundle, plan, layout, serial, execution, len(events))
    corun = CorunAudit(bundle, plan, layout, serial, execution, len(events))
    ranges = []

    # A final cancellation may drain every slot without dispatching another step.
    for index in range(len(events)+1):
        event = events[index] if index < len(events) else None
        start = event["start_ns"] if event else elapsed
        require(previous <= start <= elapsed, "non-monotonic replay clock")
        while next_cancel < len(deadlines) and deadlines[next_cancel][0] <= start:
            deadline, rid = deadlines[next_cancel]
            next_cancel += 1
            if rid in done:
                continue
            o = outputs[rid]
            require(o["finish_reason"] == "cancelled" and
                    max(previous, deadline) <= o["finish_ns"] <= start, "missed cancellation")
            if current == rid or prefilled[rid]:
                require(active.pop(o["slot"], None) == rid, "released an inactive slot")
                if current == rid:
                    current = begin = 0
                cancelled += 1
            else:
                require(o["slot"] is None, "waiting request occupied a slot")
            done.add(rid)
        if event is None:
            break
        end, p, batch = event["end_ns"], event["prefill"], event["decodes"]
        require(event["epoch"] == index and start <= end <= elapsed and (p or batch),
                "invalid replay epoch")
        while next_request < len(requests) and requests[next_request]["id"] in done:
            next_request += 1
        if not current and len(active) < slots and next_request < len(requests):
            r = requests[next_request]
            if r["arrival_ns"] <= start:
                current = r["id"]
                o = outputs[current]
                free = next(i for i in range(slots) if i not in active)
                require(o["admitted_ns"] == start and o["slot"] == free, "invalid admission or slot")
                active[free] = current
                next_request += 1
                admitted += 1
        require(p == current, "out-of-order Prefill")
        observed = ([event.get("layer_begin"), event.get("layer_end")]
                    if "layer_begin" in event or "layer_end" in event else None)
        stop = check_slice(plan, layout, p, begin, observed)
        ranges.append([begin, stop])
        executed += stop - begin
        eligible = sorted((s for s, i in active.items() if generated[i]),
                          key=lambda s: (s-cursor) % slots)
        require(batch == [active[s] for s in eligible[:layout["decode_batch"]]],
                "invalid Decode rotation or dependency")
        if batch:
            cursor = (outputs[batch[-1]]["slot"]+1) % slots
        samples = list(batch)
        pos = prefilled[p] if p else 0
        if p:
            length = len(inputs[p]["prompt"])
            require(event["chunk"] == min(plan["chunk_m"], length-prefilled[p]),
                    "invalid Prefill chunk")
            chunks += begin == 0
            if stop == layers:
                prefilled[p] += event["chunk"]
                if prefilled[p] == length:
                    samples.append(p)
                    current = 0
        else:
            require(event["chunk"] == 0, "spurious prompt rows")
        steps += len(batch)
        peak = max(peak, len(batch))
        kv_sum = sum(prefilled[i] + generated[i] for i in batch)
        corun_ko = None
        if corun.policy:
            do_serial, corun_ko = corun.epoch(dispatch, event["chunk"], pos, begin, stop, batch, kv_sum)
        elif joint.policy:
            do_serial = joint.epoch(dispatch, event["chunk"], pos, begin, stop, batch, kv_sum)
        else:
            do_serial = serial_epoch(plan, int(serial), begin, event["chunk"], batch, kv_sum,
                                     decode_thread=bool(layout.get("decode_thread")), end=stop)
        if not do_serial:
            dispatch.paired_epoch(index, begin, stop, pos=pos, count=len(batch), k_ovlp=corun_ko)
            paired += 1
            paired_decodes += len(batch)
        begin = 0 if stop == layers else stop
        for rid in samples:
            r, o, j = inputs[rid], outputs[rid], generated[rid]
            require(j < len(o["token_ids"]) and o["token_ns"][j] == end,
                    "missing or mistimed token")
            generated[rid] += 1
            if o["token_ids"][j] == r["eos_token"] or generated[rid] == r["max_new_tokens"]:
                require(o["finish_reason"] != "cancelled" and o["finish_ns"] == end,
                        "natural completion must commit before cancellation")
                del active[o["slot"]]
                done.add(rid)
        previous = end
    require(not active and done == inputs.keys() and
            all(generated[i] == len(o["token_ids"]) for i, o in outputs.items()),
            "incomplete replay or unaccounted tokens")
    published = sum(bool(n) for n in generated.values())
    joint.finish()
    corun.finish()
    dispatch.check(execution)
    if layout.get("fast_runtime"):
        exp_cmds = ring_command_count(plan, layout, (e["decodes"] for e in events), published)
    else:
        exp_cmds = steps * layers * plan["decode_commands_per_layer"]
    counters = dict(epochs=len(events), chunks=chunks, decode_steps=steps, paired_steps=paired,
                    commands=exp_cmds,
                    plan_callbacks=0 if host else 7*executed,
                    graph_events=graph_events(plan, chunks, steps, published, admitted, cancelled, executed),
                    arena_bytes=layout["arena_bytes"], publications=published*layers)
    if layout.get("prefill_slice_layers") or "prefill_layers" in execution:
        counters["prefill_layers"] = executed
        execution["layer_ranges"] = ranges
    if "paired_gqa_lowering" in plan:
        from .paired_gqa import paired_work
        observed = dict(execution, events=[[e["epoch"], e["prefill"], 0, e["chunk"]] for e in events])
        counters["plan_callbacks"] = paired_work(observed, plan["paired_gqa_lowering"]["ffn_width"])["callbacks"]
    for field, value in counters.items():
        require(execution.get(field) == value, f"replay counter mismatch: {field}")
    require(paired or not execution["paired_in_flight_ticks"], "spurious paired ticks")
    for o in results:
        o["prefilled"] = prefilled[o["id"]]
    execution.update(peak_decode_batch=peak, paired_decode_steps=paired_decodes,
                     slots=[o["slot"] for o in results], timed_events=events,
                     events=[[e["epoch"], e["prefill"], (e["decodes"] or [0])[0], e["chunk"]]
                             for e in events], decode_batches=[e["decodes"] for e in events])


def replay(bundle, requests_path, out, *, engine="host", slots=2, decode_batch=1,
           policy="cross", tokenizer=None, simulator=GEM5, max_ticks=MAX_TICKS,
           memory_gib=None, pim_detail=None, stable_argv=False,
           pim_quantum_divisor=None, pim_host_turn_ns=0.0, pim_rank_stagger=False,
           pim_dual_row_buffer=False, pim_cacheable_io=None, num_cores=None,
           private_l2=None, prefill_threads=None, decode_thread=None,
           fast_zero_weights=False, prefill_slice_layers=0, attention_order="fused",
           tpot_slo_ns=0, ttft_slo_ns=0, slice_coarse=0, pim_phase_aware=None,
           scheduler_policy="cadence", scheduler_perm_shift=2,
           joint_policy=None, corun_policy=None, decode_budget_us=0):
    """Replay timed requests against a compiled bundle, with one clock origin per run."""
    require(engine in ("host", "sde", "gem5") and policy in ("cross", "serial", "adaptive"),
            "invalid execution mode")
    require(not (joint_policy and corun_policy), "cannot combine --joint-policy and --corun-policy")
    require(scheduler_policy in ("cadence", "r-grid", "compiler-profile", "compiler-permuted"),
            "invalid scheduler_policy")
    require(type(scheduler_perm_shift) is int and scheduler_perm_shift in (1, 2, 3),
            "scheduler_perm_shift must be 1, 2 or 3")
    require(not pim_detail or engine == "gem5", "detailed PIM timing requires gem5")
    require(type(max_ticks) is int and 0 < max_ticks < 2**64, "invalid simulation tick limit")
    bundle, out = Path(bundle).resolve(), Path(out).resolve()
    cfg, plan, manifest = open_bundle(bundle)
    (prefill_threads, decode_thread, num_cores, private_l2, pim_detail,
     pim_quantum_divisor, pim_cacheable_io) = resolve_launch(
        plan, engine, prefill_threads, decode_thread, num_cores, private_l2, pim_detail,
        pim_quantum_divisor, pim_cacheable_io, pim_host_turn_ns, pim_rank_stagger, pim_dual_row_buffer)
    from .deployment import _launch_options
    _launch_options(dict(pim_rank_stagger=pim_rank_stagger, pim_dual_row_buffer=pim_dual_row_buffer,
                         pim_quantum_divisor=pim_quantum_divisor, pim_host_turn_ns=pim_host_turn_ns,
                         tpot_slo_ns=tpot_slo_ns, ttft_slo_ns=ttft_slo_ns, slice_coarse=slice_coarse),
                    cfg["num_hidden_layers"])
    require(not slice_coarse or slice_coarse >= prefill_slice_layers,
            "coarse slice must be at least the fine slice width")
    tp = check_backend(manifest, engine, fast_zero_weights)
    ffn_tp = manifest.get("ffn_tensor_parallel", tp)
    require(not prefill_slice_layers or manifest.get("prefill_slice_version") == 1,
            "rebuild the bundle for sliced Prefill")
    require(manifest.get("stream_version") == 1, "rebuild the bundle for timed replay")
    requests = read_arrivals(requests_path, cfg, tokenizer)
    fast_rt = bool(manifest.get("fast_runtime"))
    min_slice_ov = 0
    if scheduler_policy != "cadence":
        sp_meta = plan.get("stage_profile")
        require(engine != "host" and policy == "cross" and tpot_slo_ns > 0 and prefill_slice_layers > 0
                and isinstance(sp_meta, dict) and sp_meta.get("mlir_verified") is True,
                "model-guided replay requires sde/gem5 cross mode, verified stage_profile, "
                "positive tpot_slo_ns and prefill_slice_layers > 0")
        b64 = sp_meta["buckets"][2]
        exp_threads = max(int(b64["attn_groups"]) * int(b64["tp_attn"]),
                          int(b64["ffn_groups"]) * int(b64["tp_ffn"]))
        require(prefill_threads == exp_threads,
                f"scheduler_policy={scheduler_policy} requires prefill_threads={exp_threads} matching stage_profile")
        min_slice_ov = min(prefill_slice_layers, 2)
    layout = prepare_batch(cfg, requests, slots, False, decode_batch, memory_gib, manifest["abi"],
                           plan.get("placement"), fast_runtime=fast_rt, prefill_slice_layers=prefill_slice_layers,
                           tensor_parallel=tp, prefill_threads=prefill_threads, paired_gqa_tp8=tp == 8,
                           min_slice_override=min_slice_ov, joint_trace=joint_policy is not None,
                           corun_trace=corun_policy is not None)
    apply_ffn_grid_layout(layout, cfg, tp, prefill_threads, ffn_tp if tp > 1 else None)
    apply_head_layout(layout, cfg, manifest, memory_gib)
    if "decode_micro_batch" in plan:
        require(decode_thread, "Decode micro-batches need a dedicated worker")
        layout["decode_micro_batch"] = plan["decode_micro_batch"]
    if manifest.get("tail_tiles"):
        layout["tail_tiles"] = True
    set_attention_order(layout, manifest, engine, attention_order)
    if decode_thread:
        layout["decode_thread"] = True
    set_phase_policy(layout, plan, policy, pim_phase_aware)
    if fast_zero_weights:
        layout["fast_zero_weights"] = True
    if tpot_slo_ns > 0:
        require(prefill_slice_layers > 0, "runtime dynamic K_eff requires prefill_slice_layers > 0")
        layout["tpot_slo_ns"] = int(tpot_slo_ns)
    if ttft_slo_ns > 0:
        layout["ttft_slo_ns"] = int(ttft_slo_ns)
    if slice_coarse > 0:
        layout["slice_coarse"] = int(slice_coarse)
    if scheduler_policy != "cadence":
        layout["scheduler_policy"] = scheduler_policy
        if scheduler_policy == "compiler-permuted":
            layout["scheduler_perm_shift"] = int(scheduler_perm_shift)
    if engine == "gem5":
        apply_tensor_l2(layout, plan, private_l2)
        require(manifest["doorbell_va"] == WIDE_DOORBELL, "rebuild with wide MMIO for replay")
        require(requests[-1]["arrival_ns"]*1000 < max_ticks, "arrival exceeds gem5 ROI tick limit")
        layout.update(doorbell_va=manifest["doorbell_va"], pim_detail=pim_detail)
        if pim_quantum_divisor != 2:
            layout["pim_quantum_divisor"] = pim_quantum_divisor
        if pim_host_turn_ns > 0:
            layout["pim_host_turn_ns"] = pim_host_turn_ns
        if pim_rank_stagger:
            layout["pim_rank_stagger"] = True
        if pim_dual_row_buffer:
            layout["pim_dual_row_buffer"] = True
        if pim_cacheable_io:
            layout["pim_cacheable_io"] = True
        if num_cores != 1:
            layout["num_cores"] = num_cores
        if private_l2:
            layout["private_l2"] = True
        if stable_argv:
            layout["stable_argv"] = True
    if corun_policy is not None:
        from .corun_joint import configure as configure_corun
        configure_corun(layout, plan, engine, policy, corun_policy, decode_budget_us)
    else:
        from .joint import configure
        configure(layout, plan, engine, policy, joint_policy, decode_budget_us)
    out.mkdir(parents=True)
    write(out / "requests.json", requests)
    case = out / f"{engine}-{policy}"
    case.mkdir()
    mode_code = {"cross": 0, "serial": 1, "adaptive": 2}[policy]
    _encode(case / "batch.bin", requests, layout, mode_code)
    execution = launch(bundle, case, engine, policy, simulator, layout, max_ticks, replay=True)
    results, events = _decode(case / "actual.bin", requests, execution, layout, cfg, tokenizer)
    _audit(requests, results, events, execution, plan, layout, mode_code, engine == "host",
           bundle=bundle)
    report = dict(model=cfg["model_name"], source=manifest["source"], abi=manifest["abi"],
                  stream_version=manifest["stream_version"], policy=policy, engine=engine,
                  clock="gem5" if engine == "gem5" else "CLOCK_MONOTONIC",
                  memory=layout, requests=results, execution=execution,
                  metrics=metrics(results, execution["elapsed_ns"]),
                  bundle_sha256=digest(bundle / "manifest.json"),
                  requests_sha256=digest(out / "requests.json"),
                  output_sha256=digest(case / "actual.bin"))
    if fast_zero_weights:
        report.update(source="zero-timing", timing_only=True)
    if engine == "gem5":
        # A cancelled partial prompt consumed ACE work but never published KV.
        emitted = [(r, o) for r, o in zip(requests, results) if o["token_ids"]]
        device = check_device(case, cfg, [o for r, o in emitted], [r for r, o in emitted],
                              execution, layout)
        require(execution["elapsed_ns"]*1000 <= device["roi_end_tick"]-device["roi_begin_tick"],
                "replay clock outside the gem5 ROI")
        report.update(device=device, simulator_sha256=digest(Path(simulator)), max_ticks=max_ticks)
    write(case / "execution.json", execution)
    write(out / "result.json", report)
    return report
