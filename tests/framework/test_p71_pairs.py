"""P7 summary audit and deliberately corrupted comparisons. No build or gem5."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/placement"))
import p71_pairs as audit
import p71_raw as raw


class RawAudit(unittest.TestCase):
    def test_no_experiment_cannot_create_a_run(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "one matching experiment"):
                raw.verify(Path(tmp), audit.load(), audit.ATTN_MACS + audit.FFN_MACS)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_receipt_rejects_changed_files_without_repair(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            files = {"stats.txt": hashlib.sha256(b"original").hexdigest()}
            receipt = json.dumps(dict(inputs={"cores": 9}, sha256=files))
            (p/"receipt.json").write_text(receipt)
            (p/"stats.txt").write_bytes(b"original")
            raw.receipt(p, {"cores": 9}, files)
            with self.assertRaisesRegex(ValueError, "receipt"):
                raw.receipt(p, {"cores": 4}, files)
            (p/"stats.txt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "receipt"):
                raw.receipt(p, {"cores": 9}, files)
            self.assertEqual((p/"receipt.json").read_text(), receipt)
            self.assertEqual((p/"stats.txt").read_bytes(), b"changed")

    def test_first_roi_only_rejects_duplicate_channel_or_truncation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"stats.txt"
            key = "board.memory.mem_ctrl1.dram.pimOpsSubmitted"
            start = "---------- Begin Simulation Statistics ----------\n"
            end = "---------- End Simulation Statistics ----------\n"
            row = f"{key} 100 # submitted\n"
            path.write_text(start+row+end+start+row.replace("100", "900")+end)
            self.assertEqual(raw.first_roi(path), {key: "100"})
            for text in (start+row, start+row+row+end):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    raw.first_roi(path)


class PairAudit(unittest.TestCase):
    def setUp(self):
        self.data = audit.load()
        self.rows = self.data["p7_aw_pim"]
        self.by_tag = {r["tag"]: r for rows in self.data.values() for r in rows}
        self.prefix = "p7_pos320_b1_s1280_"
        self.aw = self.by_tag[self.prefix + "cross_awpim"]
        self.label = "M64_pos320_B1_S1280_db1"

    def test_complete_and_independent_of_row_order(self):
        report = audit.audit(self.data)
        saved = json.loads((audit.HERE/"p71_pairs.json").read_text(encoding="utf-8"))
        for key in ("elf", "pairs", "provenance", "rows"):
            self.assertEqual(saved[key], report[key])
        self.assertEqual(set(saved["raw"]["runs"]), set(self.by_tag))
        self.assertEqual(report["rows"], 55)
        self.assertEqual(len(report["pairs"]), 9)
        self.assertEqual(len(set(report["provenance"].values())), 2)
        self.assertEqual(len(report["elf"]), 4)
        for rows in self.data.values():
            rows.reverse()
        self.assertEqual(audit.audit(self.data), report)
        pair = report["pairs"][self.label]
        serial = self.by_tag[self.prefix+"serial"]["roi_2l_us"]
        legacy = self.by_tag[self.prefix+"cross_legacy"]["roi_2l_us"]
        decode = self.by_tag[self.prefix+"decode"]["roi_2l_us"]
        self.assertAlmostEqual(pair["aw_vs_legacy_pct"], 100*(1-self.aw["roi_2l_us"]/legacy))
        self.assertAlmostEqual(pair["standalone_decode_hidden_pct"], 100*pair["aw_vs_serial_us"]/decode)

    def test_no_borrowed_denominators_and_separate_interventions(self):
        pairs = audit.audit(self.data)["pairs"]
        for label, p in pairs.items():
            self.assertEqual(p["standalone_decode_hidden_pct"] is None,
                             label.startswith(("M16_", "M32_")) or label.endswith("_db4"))
            self.assertEqual(p["qkv_includes_attention_and_o"], label.startswith("M16_"))
            self.assertEqual("full" in p["roi_us"], label.endswith("_db4"))
        self.assertIn("cross_aw_d2", pairs[self.label]["roi_us"])

    def test_slowdown_is_an_observation_not_an_audit_failure(self):
        self.aw.update(roi_2l_us=50000.0, proj_28l_ms=700.0)
        pair = audit.audit(self.data)["pairs"][self.label]
        self.assertLess(pair["aw_vs_legacy_pct"], 0)
        self.assertLess(pair["standalone_decode_hidden_pct"], 0)

    def test_missing_duplicate_and_unknown_case(self):
        removed = self.rows.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.audit(self.data)
        self.rows.append(self.aw)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.audit(self.data)
        self.rows[-1] = dict(removed, tag="unexpected_arm")
        with self.assertRaisesRegex(ValueError, "unknown"):
            audit.audit(self.data)

    def test_corrupted_pair_identity_or_work(self):
        for key, bad in dict(
            mode="serial", m=32, b=True, independent_decode_requests=2,
            phase_mode=0, sim_extra=["--pim-dual-row-buffer"],
            elf_sha256="0"*64, provenance_sha256="1"*64, weights="real",
            per_core_matrix_ops=[0]*9, pim_burst_mib=self.aw["pim_burst_mib"] + 1/256,
            gate_wait_us=1e6, dram_rd_mib=0, dram_wr_mib=0.123, refresh_deadline_misses=1,
            bus_util_pct=101, pre_ovlp_pct=0, active_2l_us=0, roi_2l_us=float("nan"),
            max_quantum_ns=float("inf"), host_blk=-1, proj_28l_ms=1,
            phase_prof=dict(self.aw["phase_prof"], qkv_us=0),
        ).items():
            with self.subTest(key=key):
                old = self.aw[key]
                self.aw[key] = bad
                with self.assertRaises(ValueError):
                    audit.audit(self.data)
                self.aw[key] = old

    def test_m16_core_distribution_even_if_total_is_unchanged(self):
        row = self.by_tag["cal_m16_pos448_b1_s1280_cross_awpim"]
        ops = row["per_core_matrix_ops"]
        ops[0], ops[4] = ops[4], ops[0]
        with self.assertRaisesRegex(ValueError, "ACE work"):
            audit.audit(self.data)

    def test_microbatch_replica_must_read_each_projection_scan(self):
        row = self.by_tag["rep_full_t4_f8_pos448_b2_s1280_db4_cross"]
        row["pim_burst_mib"] -= 889
        with self.assertRaisesRegex(ValueError, "PIM bytes"):
            audit.audit(self.data)


if __name__ == "__main__":
    unittest.main()
