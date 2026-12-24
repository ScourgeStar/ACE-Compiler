"""Run independent P8 O3 guests on physical host cores. Always simulate nine guest cores."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import p8_capture as cap
from p8_capture import fx, b, require

HERE = Path(__file__).resolve().parent


def physical_cores(allowed, root=Path("/sys/devices/system/cpu")):
    """One allowed thread per socket/core pair. Prefer the fastest physical cores."""
    groups = {}
    for cpu in sorted(allowed):
        folder = root/f"cpu{cpu}"
        try:
            pair = tuple(int((folder/"topology"/name).read_text())
                         for name in ("physical_package_id","core_id"))
        except OSError:
            pair = (0, cpu)
        try:
            speed = int((folder/"cpufreq/cpuinfo_max_freq").read_text())
        except OSError:
            speed = 0
        groups.setdefault(pair, (speed, cpu))
    return [cpu for _,cpu in sorted(groups.values(), key=lambda x:(-x[0],x[1]))]


def free_mib():
    available, = [int(s.split()[1])//1024 for s in Path("/proc/meminfo").read_text().splitlines()
                  if s.startswith("MemAvailable:")]
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup/"memory.max").exists():
        cap = (cgroup/"memory.max").read_text().strip()
        if cap.isdecimal():
            available = min(available, (int(cap)-int((cgroup/"memory.current").read_text()))//2**20)
    return available


def select(f, stage, cases, arms):
    by_name = {s["case"]:s for s in f["cases"]}
    if cases is None:
        cases = [s["case"] for s in by_name.values() if s["stage"] == stage]
    require(cases and len(set(cases)) == len(cases) and all(n in by_name and by_name[n]["stage"] == stage
            for n in cases), "unknown, duplicate or out-of-stage case")
    require(arms and len(set(arms)) == len(arms) and set(arms) <= fx.MODES.keys(), "invalid arms")
    priority = dict(aware=0, basic=1, serial=2, prefill=3, decode=4)
    def key(item):
        c,arm = item
        # Prioritize full-depth paired work, keeping controls within their stage.
        return (c["d_layers"] != 28, arm == "decode", -c["p_layers"], -c["pos"], priority[arm])
    return sorted([(by_name[n], a) for n in cases for a in arms], key=key)


def schedule(out, jobs, tasks, *, retry, reserve, profile):
    cpus = physical_cores(os.sched_getaffinity(0))
    # Includes gem5 page tables for both 16 GiB mappings. Zero weights are lazy.
    per_job = 1024 if profile=="7b" else 600
    width = min(jobs or len(cpus), len(cpus), (free_mib()-reserve)//per_job)
    require(width > 0, "insufficient available memory to start a simulator")
    available = cpus[:width]
    print(f"Host physical CPU IDs {available}, {width} slots, {reserve} MiB reserve", flush=True)
    active, failures = {}, []
    todo = list(tasks)
    while todo or active:
        for cpu, (proc, tag) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[cpu]
            available.append(cpu)
            if proc.returncode:
                failures.append(tag)
            print(tag, "exit", proc.returncode, flush=True)
        while available and todo and not failures and free_mib() >= reserve+per_job:
            cpu = min(available, key=cpus.index)
            available.remove(cpu)
            spec, arm = todo.pop(0)
            name = spec["case"]
            tag = f"{name}/{arm}"
            cmd = [sys.executable, "-B", HERE/"p8_capture.py", out, name, arm, str(cpu)]
            if retry:
                cmd.append("--retry")
            active[cpu] = subprocess.Popen(cmd), tag
            print("Start", tag, "host CPU", cpu, flush=True)
        if not active:
            require(not failures, f"failed runs {failures}, {len(todo)} pending")
            require(not todo, "insufficient available memory for remaining probes")
            break
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, help="directory created by p8_fixture.py")
    ap.add_argument("--stage", required=True, choices=("smoke", "A", "B", "C"))
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--arms", nargs="+", default=list(fx.MODES), choices=list(fx.MODES))
    ap.add_argument("--jobs", type=int, default=0, help="0 uses available physical cores within the memory budget")
    ap.add_argument("--reserve-mib", type=int, default=4096)
    ap.add_argument("--retry", action="store_true", help="keep failed attempts and retry unfinished arms")
    ap.add_argument("--plan", action="store_true")
    opts = ap.parse_args()
    out = opts.out.resolve()
    require(opts.jobs >= 0 and opts.reserve_mib >= 0, "invalid jobs or reserve")
    f,_ = fx.load(out, True)
    tasks = select(f, opts.stage, opts.cases, opts.arms)
    if opts.plan:
        for case, arm in tasks:
            print(case["case"], arm, *fx.guest_args(case, arm, f["window"]))
        return
    import fcntl
    with (out/"campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for case,arm in tasks:
            root = out/"runs"/case["case"]/arm
            attempts = list(root.glob("attempt-*"))
            done = [a for a in attempts if (a/"receipt.json").exists()]
            if done:
                require(len(done)==1, f"duplicate run {root}")
                cap.receipt(done[0], cap.identity(out, f, case, arm))
            else:
                require(not attempts or opts.retry, f"unfinished run {root}, inspect before --retry")
                pending.append((case,arm))
        print(f"Selected {len(tasks)}, pending {len(pending)}", flush=True)
        if pending:
            schedule(out, opts.jobs, pending, retry=opts.retry, reserve=opts.reserve_mib, profile=f["profile"])
        print("Captured all requested arms. Check the raw counters with p8_collect.py.", flush=True)


if __name__ == "__main__":
    main()
