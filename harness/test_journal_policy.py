"""Original exact policy semantics continued in one shared Journal."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import incremental_journal as J
import incremental_runtime as R
import journal_policy as B
import live_context as C
import live_policy as L
import pareto_policy as P
from reactive_execution import Refused


def domain():
    return {"schema": P.SCHEMA, "composition": "independent_sum", "metrics": ["tokens", "errors"],
            "context": {"scope": "synthetic-control", "population": "fixed"},
            "groups": [{"id": str(i), "options": [{"id": "cheap", "values": [1, 2], "payload": {}},
                {"id": "strong", "values": [4, 0], "payload": {}}]} for i in range(3)]}


QUERY = {"upper_bounds": [{"coefficients": [1, 0], "maximum": 9}], "lexicographic_minimize": ["errors", "tokens"]}


class JournalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="prlm-journal-policy-", dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "shared.sqlite"
        self.registry = B.install(R.Registry())
        self.journal = J.Journal(self.path, self.registry)
        self.journal.create("live", "genesis", R.Runtime({"domain": domain(), "query": QUERY, "allow": True},
            {}, self.registry, scope="live"))
        self.controller = B.Controller(self.journal, "live")

    def mutate(self, event, **values):
        self.journal.commit("live", event, expected_head=self.journal.head("live").event_id, updates=values)

    def update(self, event="policy-1", **args):
        return self.controller.update(event, "route", domain_key="domain", query_key="query", guards=["allow"], **args)

    def test_new_revision_is_byte_identical_to_original_controller(self):
        old = L.Controller(Path(self.directory.name) / "original").update(domain(), QUERY)
        current = self.update()
        self.assertEqual(C.canonical(current), C.canonical(old))
        self.assertEqual(self.controller.current("route").value["selection"], old["selection"])

    def test_legacy_import_retains_digest_and_needs_no_old_store_afterward(self):
        legacy = L.Controller(Path(self.directory.name) / "original").update(domain(), QUERY)
        imported = self.controller.import_revision("import", "route", legacy,
            domain_key="domain", query_key="query", guards=["allow"])
        self.assertEqual(imported["sha256"], legacy["sha256"])
        self.controller = B.Controller(J.Journal(self.path, B.install(R.Registry())), "live")
        self.assertEqual(self.controller.read_revision(legacy["sha256"]), legacy)
        self.assertTrue(self.journal.audit_storage()["verified"])

    def test_query_only_update_reuses_every_original_stage(self):
        first = self.update()
        changed = deepcopy(QUERY); changed["upper_bounds"][0]["maximum"] = 3
        self.mutate("query-edit", query=changed)
        self.assertEqual(self.controller.current("route").value["status"], "stale")
        second = self.update("policy-2", previous=first["sha256"])
        self.assertEqual(second["certificate"]["reused_stages"], 3)
        self.assertEqual(second["certificate"]["new_expansions"], 0)
        self.assertEqual(second["selection"]["selected"]["values"], [3, 6])

    def test_domain_edit_preserves_only_valid_prefix_and_capped_run_has_no_selection(self):
        first = self.update()
        changed = domain(); changed["groups"][1]["options"][0]["values"] = [2, 2]
        self.mutate("domain-edit", domain=changed)
        partial = self.update("partial", previous=first["sha256"], max_expansions=0)
        self.assertEqual(partial["certificate"]["reused_stages"], 1)
        self.assertEqual(self.controller.current("route").value["status"], "unresolved")
        self.assertIsNone(partial["selection"])
        final = self.update("finish", previous=partial["sha256"])
        self.assertEqual(final["selection"]["selected"], P.choose(P.solve(changed), QUERY)["selected"])

    def test_rollback_requires_matching_live_inputs_and_preserves_later_revision(self):
        first = self.update()
        changed = domain(); changed["groups"][0]["options"][0]["values"] = [10, 10]
        self.mutate("domain-edit", domain=changed)
        second = self.update("policy-2", previous=first["sha256"])
        with self.assertRaisesRegex(R.ContractError, "different current domain"):
            self.controller.activate("bad-rollback", "route", first["sha256"],
                domain_key="domain", query_key="query", guards=["allow"])
        self.mutate("restore-input", domain=domain())
        rollback = self.controller.activate("rollback", "route", first["sha256"],
            domain_key="domain", query_key="query", guards=["allow"])
        self.assertEqual(rollback, first)
        self.assertEqual(self.controller.read_revision(second["sha256"]), second)

    def test_authority_revocation_rejects_new_admission_but_retry_is_historical(self):
        first = self.update()
        self.mutate("revoke", allow=False)
        head = self.journal.head("live")
        self.assertEqual(self.update(), first)
        self.assertEqual(self.journal.head("live"), head)
        self.assertEqual(self.controller.current("route").value["status"], "denied")
        with self.assertRaises(Refused):
            self.update("forbidden")

    def test_changed_event_bytes_conflict(self):
        self.update()
        with self.assertRaises(J.Conflict):
            self.update(max_expansions=0)

    def test_unresolved_query_still_validated(self):
        changed = deepcopy(QUERY); changed["upper_bounds"][0]["coefficients"] = [-1, 0]
        self.mutate("invalid-query", query=changed)
        head = self.journal.head("live")
        with self.assertRaises(ValueError):
            self.update(max_expansions=0)
        self.assertEqual(self.journal.head("live"), head)

    def test_commit_race_does_not_publish_old_result_as_current(self):
        original = P.solve
        advanced = []
        def solve(*args, **kwargs):
            result = original(*args, **kwargs)
            if not advanced:
                advanced.append(True)
                self.mutate("racing-revocation", allow=False)
            return result
        with patch.object(P, "solve", side_effect=solve):
            with self.assertRaises(J.Conflict):
                self.update()
        self.assertNotIn(self.controller.key("active", "route"), self.journal.checkout("live").export()["facts"])

    def test_forged_or_rehashed_claims_do_not_import(self):
        legacy = L.Controller(Path(self.directory.name) / "original").update(domain(), QUERY)
        legacy["claims"]["future_accuracy_guaranteed"] = True
        legacy["sha256"] = C.digest({key: value for key, value in legacy.items() if key != "sha256"})
        with self.assertRaisesRegex(R.ContractError, "guarantee scope"):
            self.controller.import_revision("forgery", "route", legacy,
                domain_key="domain", query_key="query", guards=["allow"])

    def test_current_view_rejects_same_operation_with_another_interpretation(self):
        self.update()
        self.registry.register(B.OP, "foreign", lambda reader, params: {"status": "closed", "selection": "forged"})
        # Use the augmented registry for a deliberate imported-definition attack.
        self.journal = J.Journal(self.path, self.registry)
        self.controller = B.Controller(self.journal, "live")
        key = self.controller.key("current", "route")
        self.journal.commit("live", "replace-interpretation", expected_head=self.journal.head("live").event_id,
                            definitions={key: R.Definition(B.OP, "foreign", {})})
        with self.assertRaisesRegex(R.ContractError, "exact registered interpreter"):
            self.controller.current("route")


if __name__ == "__main__":
    unittest.main()
