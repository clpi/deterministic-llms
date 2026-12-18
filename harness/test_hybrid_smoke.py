"""Integration-audit controls; synthetic backends, no GPU or provider calls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hybrid_live as L
import hybrid_smoke as G
import hybrid_solver as H
import nemotron_eval as N
import selective_policy as S
from test_hybrid_live import FakeLM
from test_nemotron_eval import backend


class SmokeTests(unittest.TestCase):
    def fixture(self):
        rows = []
        original = N.LazyVLLMBackend
        def factory(*args, **kwargs):
            return original(*args, **kwargs, loader=lambda c, p: (backend(c),
                {"runtime_sha256": "3" * 64, "model_files_sha256": "4" * 64}))
        with tempfile.TemporaryDirectory() as d, patch.object(N, "LazyVLLMBackend", side_effect=factory):
            for index, case in enumerate(G.PLAN):
                lm = FakeLM([r"\boxed{42}"] * 8)
                L.solve(case["problem"], case["id"], Path(d)/str(index),
                        mode=case["mode"], small_budget=case["small_budget"],
                        small_loader=lambda: (lm, {"synthetic": True}),
                        cache_path=Path(d)/"cache.sqlite", cache_namespace="synthetic-smoke-control")
                rows.append(G.bundle(Path(d)/str(index), index))
        return rows

    def test_full_audit_replays_both_stages_and_retains_exact_warm_evidence(self):
        audit = G.check_rows(self.fixture(), require_production=False)
        self.assertTrue(audit["verified"])
        self.assertFalse(audit["mathematical_correctness_certified"])
        self.assertEqual([r["new_generated_tokens"] for r in audit["cases"]], [300, 103, 0])
        self.assertEqual(audit["cases"][2]["cache_hits"], 2)

    def test_fewer_cases_and_changed_input_are_rejected(self):
        rows = self.fixture()
        with self.assertRaises(ValueError): G.check_rows(rows[:2], require_production=False)
        rows[0]["case"] = dict(rows[0]["case"], problem="altered")
        rows[0]["sha256"] = H.digest({k:v for k,v in rows[0].items() if k != "sha256"})
        with self.assertRaises(ValueError): G.check_rows(rows, require_production=False)

    def test_rehashed_warm_accounting_tamper_is_rejected(self):
        rows = self.fixture()
        value = json.loads(rows[2]["files"]["RESULT.json"])
        value["incremental_reuse"]["new_consumed_cost"] = 1
        value["sha256"] = H.digest({k:v for k,v in value.items() if k != "sha256"})
        rows[2]["files"]["RESULT.json"] = json.dumps(value)
        rows[2]["sha256"] = H.digest({k:v for k,v in rows[2].items() if k != "sha256"})
        with self.assertRaises(ValueError): G.check_rows(rows, require_production=False)

    def test_small_backend_overrun_propagates_out_of_budgeted_solver(self):
        lm = FakeLM([r"\boxed{42}"])
        lm.generate = lambda *a, **kw: [([1] * 513, [])]
        with tempfile.TemporaryDirectory() as d, self.assertRaises(S.ContractViolation):
            L.solve("6 times7?", "overrun", d, mode="small_only", small_loader=lambda: (lm, {}))


if __name__ == "__main__":
    unittest.main()
