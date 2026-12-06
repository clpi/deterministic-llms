from pathlib import Path
import tempfile
import unittest
from copy import deepcopy

from hf_receipts import BudgetLedger


class TerminalBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.b = BudgetLedger(Path(self.tmp.name)/"ledger.json", cap="30")
        self.b.reserve("smoke", "1.80", "20m", job_id="j")
        self.p = {"id": "j", "created_at": "2026-12-06T04:00:11.232Z",
                  "finished_at": "2026-12-06T04:02:37.807Z", "status": {"stage": "ERROR"}}

    def tearDown(self): self.tmp.cleanup()

    def test_tightening_remains_a_bound_not_an_invoice(self):
        row = self.b.tighten_terminal_bound("smoke", self.p, hardware_only=True)
        self.assertEqual(row["ceiling_usd"], "0.15")
        self.assertEqual(row["initial_ceiling_usd"], "0.60")
        self.assertIsNone(row["actual_usd"])
        self.assertFalse(row["terminal_upper_bound_evidence"]["is_actual_billed_charge"])
        self.assertEqual(self.b.status()["committed_usd"], "0.15")

    def test_live_wrong_identity_and_missing_scope_never_release_reservation(self):
        for field, value in [("status", {"stage": "RUNNING"}), ("id", "other"),
                             ("finished_at", "2026-12-06T03:00:00Z")]:
            p = deepcopy(self.p); p[field] = value
            with self.assertRaises(ValueError): self.b.tighten_terminal_bound("smoke", p, hardware_only=True)
        with self.assertRaises(ValueError): self.b.tighten_terminal_bound("smoke", self.p)
        self.assertEqual(self.b.status()["committed_usd"], "0.60")

    def test_long_queue_cannot_artificially_increase_or_release_ceiling(self):
        p = deepcopy(self.p); p["finished_at"] = "2026-12-06T06:00:00Z"
        row = self.b.tighten_terminal_bound("smoke", p, hardware_only=True)
        self.assertEqual(row["ceiling_usd"], "0.60")
        self.b.settle("smoke", "0.05")
        with self.assertRaises(ValueError): self.b.tighten_terminal_bound("smoke", self.p, hardware_only=True)


if __name__ == "__main__": unittest.main()
