"""P8 host placement, fairness, receipt integrity and cross-build comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parents[2]/"experiments/placement"
sys.path.insert(0, str(HERE))
import bench_p8
import p8_capture as cap
import p8_collect as collect
from p8_fixture import b, design, guest_args, MODES


class Campaign(unittest.TestCase):
    def test_one_allowed_sibling_per_physical_core(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            for cpu,core,mhz in [(0,0,5500),(1,0,5500),(2,1,5500),(3,1,5500),(16,8,4200),(17,9,4200)]:
                folder = root/f"cpu{cpu}"
                (folder/"topology").mkdir(parents=True)
                (folder/"cpufreq").mkdir()
                (folder/"topology/core_id").write_text(str(core))
                (folder/"topology/physical_package_id").write_text("0")
                (folder/"cpufreq/cpuinfo_max_freq").write_text(str(mhz*1000))
            self.assertEqual(bench_p8.physical_cores({16,3,1,0,17},root), [0,3,16,17])

    def test_stage_selection_and_argv(self):
        f = dict(cases=design("7b"))
        tasks = bench_p8.select(f,"A",None,list(MODES))
        self.assertEqual(len(tasks),30)
        self.assertEqual({case["d_layers"] for case,arm in tasks[:8]}, {28})
        for case in f["cases"]+design("tiny"):
            commands = [guest_args(case,a,16<<30) for a in MODES]
            self.assertEqual(len({tuple(map(len,c)) for c in commands}),1)
            self.assertEqual({c[14] for c in commands}, {",".join(map(str,case["input_kv"]))})
            self.assertEqual({tuple(c[1:10]+c[11:]) for c in commands},
                             {tuple(commands[0][1:10]+commands[0][11:])})
            self.assertEqual([c[10] for c in commands], ["0","0","0","0","1"])
        for stage,names,arms in [("A",["mixed"],["basic"]),("B",["mixed","mixed"],["basic"]),
                                 ("C",None,["basic","basic"]),("smoke",None,["aware"])]:
            with self.assertRaises(ValueError):
                bench_p8.select(f,stage,names,arms)

    def test_no_reuse_after_change(self):
        with TemporaryDirectory() as td:
            path = Path(td)
            for name in cap.RAW:
                (path/name).write_text(name)
            key = dict(arm="serial")
            b.write(path/"receipt.json",dict(inputs=key,returncode=0,
                    sha256={name:b.digest(path/name) for name in cap.RAW}))
            cap.receipt(path,key)
            with self.assertRaises(ValueError):
                cap.receipt(path,dict(arm="basic"))
            (path/"stats.txt").write_text("changed")
            with self.assertRaises(ValueError):
                cap.receipt(path,key)

    def test_archived_work_and_negative_controls(self):
        r = b.read(HERE/"p8_smoke.json")
        self.assertEqual(r["specs"],design("tiny"))
        self.assertEqual(len(r["rows"]),20)
        for spec in r["specs"]:
            name = spec["case"]
            group = {row["arm"]:row for row in r["rows"] if row["case"]==name}
            collect.equal_work(group)
            self.assertAlmostEqual(group["basic"]["roi_us"]-group["aware"]["roi_us"],
                                   r["comparisons"][name]["basic_minus_aware_us"])
            if not spec["gate"]:
                self.assertEqual(group["aware"]["gate_wait_us"],0)
            group["basic"]["commands"] += 1
            with self.assertRaises(ValueError):
                collect.equal_work(group)

    def test_candidate_integrity_and_regressions(self):
        ref = b.read(HERE/"p8_smoke.json")
        new = deepcopy(ref)
        new["rows"][0]["roi_us"] *= 1.1
        contrast = collect.compare(ref,new)["cases"]["boundary"]["prefill"]
        self.assertAlmostEqual(contrast["saved_pct"],-10)
        new["tools"]["ace-opt"]="f"*64
        with self.assertRaises(ValueError):
            collect.compare(ref,new)
        collect.compare(ref,new,compiler_change=True)
        new["tools"]["gem5.fast"]="a"*64
        with self.assertRaises(ValueError):
            collect.compare(ref,new,compiler_change=True)
        for k in ("matrix_ops","macs","commands","kv_visible_bytes","refresh_deadline_misses"):
            changed = deepcopy(ref)
            changed["rows"][1][k] += 1
            with self.assertRaises(ValueError):
                collect.compare(ref,changed)
        with self.assertRaises(ValueError):
            collect.compare(ref,dict(ref,rows=ref["rows"][:-1]))


if __name__ == "__main__":
    unittest.main()
