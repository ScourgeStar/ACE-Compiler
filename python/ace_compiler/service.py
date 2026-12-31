"""One resident model and a loopback HTTP interface for controlled serving experiments."""
from collections import deque
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import threading
import time

from .dispatch import phase_args, set_phase_policy
from .framework import apply_head_layout, digest, open_bundle, prepare_batch, require, resolve_launch, write
from .prefill import apply_ffn_grid_layout, check_backend, set_attention_order
from .replay import _audit, metrics
from .requests import normalize_requests, decode_tokens


class Worker:
    """The scheduler thread exclusively owns both pipes and all device state."""

    def __init__(self, bundle, engine, layout, serial, log):
        cmd = [bundle / f"ace-{engine}"]
        if layout.get("prefill_threads", 1) > 1:
            cmd.extend(["--prefill-threads", str(layout["prefill_threads"])])
        if layout.get("decode_thread"):
            cmd.append("--decode-thread")
        cmd.extend(phase_args(layout, "serial" if serial == 1 else "cross"))
        if layout.get("attention_order"):
            cmd.extend(["--attention-order", layout["attention_order"]])
        if layout.get("prefill_slice_layers"):
            cmd.extend(["--prefill-slice-layers", str(layout["prefill_slice_layers"])])
        cmd.extend(["--live", bundle / "weights.bin"])
        if engine == "sde":
            require("ACE_SDE" in os.environ, "missing ACE_SDE")
            cmd = [os.environ["ACE_SDE"], "-future-ag", "--", *cmd]
        with log.open("xb") as f:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=f, start_new_session=True)
        try:
            self.send(0x41434553, layout["slots"], layout["capacity"], layout["decode_batch"],
                      serial, layout["window_bytes"] & 0xffffffff, layout["window_bytes"] >> 32)
            require(self.ready, "worker did not initialize")
        except BaseException:
            self.close()
            raise

    def send(self, *words):
        self.proc.stdin.write(struct.pack(f"<{len(words)}I", *words))
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("resident worker exited, see worker.log")
        answer = json.loads(line)
        self.ready = bool(answer.get("ready"))
        return answer

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            self.proc.stdout.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()


class Conflict(ValueError):
    pass


class Session:
    """One session retains the request log for interval auditing after drain."""

    def __init__(self, bundle, out, *, engine="host", policy="cross", slots=2, capacity=None,
                 decode_batch=1, max_pending=256, memory_gib=None, tokenizer=None,
                 prefill_slice_layers=0, prefill_threads=None, decode_thread=None, attention_order="fused",
                 pim_phase_aware=None):
        require(engine in ("sde", "host") and policy in ("serial", "cross", "adaptive"), "bad live policy or engine")
        require(type(slots) is int and 0 < slots <= 65536 and
                type(max_pending) is int and max_pending > 0, "invalid slot or backlog limit")
        bundle, self.out = Path(bundle).resolve(), Path(out).resolve()
        self.cfg, self.plan, self.manifest = open_bundle(bundle)
        tp = check_backend(self.manifest, engine)
        prefill_threads, decode_thread, *_ = resolve_launch(self.plan, engine, prefill_threads, decode_thread)
        ffn_tp = self.manifest.get("ffn_tensor_parallel", tp)
        require(self.manifest.get("stream_version") == 1, "rebuild the bundle for serving")
        require(not prefill_slice_layers or self.manifest.get("prefill_slice_version") == 1,
                "rebuild the bundle for sliced Prefill")
        self.bundle_hash = digest(bundle / "manifest.json")
        self.engine, self.policy, self.tokenizer = engine, policy, tokenizer
        limit = self.cfg["max_position_embeddings"]
        self.cap = min(512, limit) if capacity is None else capacity
        require(type(self.cap) is int and 0 < self.cap <= limit, "invalid per-slot capacity")
        # Reserve a worst-case live set even when the first arrival is short.
        budget = [dict(prompt=range(self.cap), max_new_tokens=1)]*slots
        fast_rt = bool(self.manifest.get("fast_runtime"))
        self.layout = prepare_batch(self.cfg, budget, slots, False, decode_batch, memory_gib,
                                    placement=self.plan.get("placement"), fast_runtime=fast_rt,
                                    tensor_parallel=tp, prefill_threads=prefill_threads, paired_gqa_tp8=tp == 8,
                                    prefill_slice_layers=prefill_slice_layers)
        apply_ffn_grid_layout(self.layout, self.cfg, tp, prefill_threads, ffn_tp if tp > 1 else None)
        apply_head_layout(self.layout, self.cfg, self.manifest, memory_gib)
        if "decode_micro_batch" in self.plan:
            require(decode_thread, "Decode micro-batches need a dedicated worker")
            self.layout["decode_micro_batch"] = self.plan["decode_micro_batch"]
        if decode_thread:
            self.layout["decode_thread"] = True
        set_phase_policy(self.layout, self.plan, policy, pim_phase_aware)
        if self.manifest.get("tail_tiles"):
            self.layout["tail_tiles"] = True
        set_attention_order(self.layout, self.manifest, engine, attention_order)
        self.out.mkdir(parents=True)
        self.cv = threading.Condition()
        self.waiting, self.cancels = deque(), deque()
        self.inputs, self.outputs, self.events = {}, {}, []
        self.pending, self.max_pending = 0, max_pending
        self.draining = False
        mode_code = {"cross": 0, "serial": 1, "adaptive": 2}[policy]
        self.worker = Worker(bundle, engine, self.layout, mode_code, self.out / "worker.log")
        self.origin = time.monotonic_ns()
        self.last = -1

    def now(self):
        # Enforce a total order even on clocks coarser than a nanosecond.
        self.last = max(time.monotonic_ns() - self.origin, self.last + 1)
        return self.last

    def submit(self, data):
        rows = data if isinstance(data, list) else [data]
        require(all(isinstance(r, dict) and "arrival_epoch" not in r for r in rows),
                "live arrivals are timestamped on submission")
        entries = normalize_requests(deepcopy(rows), self.cfg, self.tokenizer)
        require(all(len(r["prompt"])+r["max_new_tokens"]-1 <= self.cap for r in entries),
                "request exceeds the session capacity")
        with self.cv:
            if self.draining or any(r["id"] in self.inputs for r in entries):
                raise Conflict("draining or duplicate request ID")
            if self.pending + len(entries) > self.max_pending:
                raise OverflowError("request backlog full")
            now = self.now()
            for r in entries:
                rid = r["id"]
                del r["arrival_epoch"]
                r.update(arrival_ns=now, cancel_ns=None)
                self.inputs[rid] = r
                self.outputs[rid] = dict(id=rid, arrival_ns=now, cancel_ns=None, admitted_ns=None,
                                         first_token_ns=None, finish_ns=None, finish_reason=None,
                                         slot=None, token_ids=[], token_ns=[], valid_kv=0, prefilled=0)
                self.waiting.append(rid)
            self.pending += len(entries)
            self.cv.notify()
            return dict(ids=[r["id"] for r in entries], arrival_ns=now)

    def cancel(self, rid):
        with self.cv:
            o = self.outputs[rid]
            if o["finish_reason"] is not None:
                raise Conflict("request already finished")
            if o["cancel_ns"] is None:
                o["cancel_ns"] = self.inputs[rid]["cancel_ns"] = self.now()
                self.cancels.append(rid)
                self.cv.notify()
            return dict(id=rid, cancel_ns=o["cancel_ns"])

    def status(self, rid=None):
        with self.cv:
            if rid is None:
                return dict(pending=self.pending, draining=self.draining, epochs=len(self.events))
            item = deepcopy(self.outputs[rid])
        if self.tokenizer and item["token_ids"]:
            item["text"] = decode_tokens(self.tokenizer, item["token_ids"])
        return item

    def drain(self):
        with self.cv:
            self.draining = True
            self.cv.notify_all()

    def step(self):
        with self.cv:
            start = self.now()
            while self.cancels:
                rid = self.cancels.popleft()
                o = self.outputs[rid]
                if o["finish_reason"]:
                    continue  # The in-flight epoch reached EOS or its cap.
                if o["slot"] is not None:
                    require(self.worker.send(2, rid)["cancelled"] == rid, "wrong cancellation owner")
                o.update(finish_reason="cancelled", finish_ns=start)
                self.pending -= 1
            while self.waiting and self.outputs[self.waiting[0]]["finish_reason"]:
                self.waiting.popleft()
            if not self.pending:
                return
            if self.waiting and self.worker.ready:
                rid = self.waiting.popleft()
                r = self.inputs[rid]
                eos = 0xffffffff if r["eos_token"] is None else r["eos_token"]
                slot = self.worker.send(1, rid, len(r["prompt"]), r["max_new_tokens"], eos, *r["prompt"])["slot"]
                self.outputs[rid].update(slot=slot, admitted_ns=start)

        # No lock during the forward pass. Concurrent submissions and DELETE
        # operations become visible at the next boundary, even under SDE.
        event = self.worker.send(3)
        with self.cv:
            end = self.now()
            samples = event.pop("samples")
            event.pop("ready")
            event.update(start_ns=start, end_ns=end)
            self.events.append(event)
            # A slice executes prompt rows but commits them only at the last layer.
            # Unsliced legacy workers report a whole chunk without layer fields.
            layers = self.plan["layers"]
            if event["prefill"] and event.get("layer_end", layers) == layers:
                self.outputs[event["prefill"]]["prefilled"] += event["chunk"]
            for rid, token, done in samples:
                o, r = self.outputs[rid], self.inputs[rid]
                require(0 <= token < self.cfg["vocab_size"], "invalid generated token")
                o["token_ids"].append(token)
                o["token_ns"].append(end)
                o["first_token_ns"] = o["token_ns"][0]
                o["valid_kv"] = len(r["prompt"]) + len(o["token_ids"]) - 1
                if done:
                    o.update(finish_reason="eos" if token == r["eos_token"] else "length", finish_ns=end)
                    self.pending -= 1

    def run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending or self.draining)
                if self.draining and not self.pending:
                    break
            self.step()
        elapsed = self.now()
        stats = self.worker.send(4)
        require(self.worker.proc.wait() == 0, "resident worker failed during shutdown")
        stats.update(elapsed_ns=elapsed)
        inputs, rows = list(self.inputs.values()), [self.status(i) for i in self.inputs]
        mode_code = {"cross": 0, "serial": 1, "adaptive": 2}[self.policy]
        _audit(inputs, rows, self.events, stats, self.plan, self.layout,
               mode_code, self.engine == "host")
        write(self.out / "requests.json", inputs)
        report = dict(model=self.cfg["model_name"], source=self.manifest["source"],
                      abi=self.manifest["abi"], stream_version=self.manifest["stream_version"],
                      capacity_limit=self.cap, max_pending=self.max_pending,
                      bundle_sha256=self.bundle_hash, engine=self.engine, policy=self.policy,
                      clock="monotonic_ns", memory=self.layout, execution=stats, requests=rows,
                      requests_sha256=digest(self.out / "requests.json"), metrics=metrics(rows, elapsed))
        write(self.out / "result.json", report)
        return report

    def close(self):
        self.worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def serve(bundle, out, *, port=0, **options):
    """Listen only on the local experiment host. Drain on POST /drain or SIGINT."""
    require(0 <= port <= 65535, "invalid port")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def dispatch(self):
            if self.path == "/status" and self.command == "GET":
                return 200, session.status()
            if self.command == "POST" and self.path == "/drain":
                session.drain()
                return 202, dict(draining=True)
            if self.command == "POST" and self.path == "/requests":
                length = int(self.headers.get("Content-Length", "0"))
                require(0 < length <= (16 << 20), "expected a JSON body of at most 16 MiB")
                return 202, session.submit(json.loads(self.rfile.read(length)))
            prefix = "/requests/"
            if self.path.startswith(prefix) and self.path[len(prefix):].isdecimal():
                rid = int(self.path[len(prefix):])
                if self.command == "GET":
                    return 200, session.status(rid)
                if self.command == "DELETE":
                    return 202, session.cancel(rid)
            return 404, dict(error="unknown endpoint")

        def do_GET(self):
            try:
                code, data = self.dispatch()
            except KeyError:
                code, data = 404, dict(error="unknown request")
            except Conflict as exc:
                code, data = 409, dict(error=str(exc))
            except OverflowError as exc:
                code, data = 429, dict(error=str(exc))
            except ValueError as exc:
                code, data = 400, dict(error=str(exc))
            self.reply(code, data)

        do_POST = do_DELETE = do_GET

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        session = Session(bundle, out, **options)
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        previous = {}
        try:
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous[sig] = signal.signal(sig, lambda *_: session.drain())
            listener.start()
            addr = dict(url=f"http://127.0.0.1:{server.server_port}", out=str(session.out))
            write(session.out / "endpoint.json", addr)
            print(json.dumps(addr), flush=True)
            return session.run()["metrics"]
        finally:
            if listener.is_alive():
                server.shutdown()
                listener.join()
            session.close()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
