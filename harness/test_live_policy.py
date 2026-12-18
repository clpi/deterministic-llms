from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import live_context as C
import live_policy as L
import pareto_policy as P


def domain():
    return {"schema": P.SCHEMA, "composition": "independent_sum", "metrics": ["tokens", "errors"],
            "context": {"scope": "synthetic-control", "population": "fixed"},
            "groups": [{"id": str(i), "options": [
                {"id": "cheap", "values": [1, 2], "payload": {}},
                {"id": "strong", "values": [4, 0], "payload": {}}]} for i in range(3)]}


QUERY = {"upper_bounds": [{"coefficients": [1, 0], "maximum": 9}],
         "lexicographic_minimize": ["errors", "tokens"]}


class LivePolicyTests(unittest.TestCase):
    def test_query_change_reuses_every_optimization_stage(self):
        with tempfile.TemporaryDirectory() as d:
            c = L.Controller(d); a = c.update(domain(), QUERY)
            query = deepcopy(QUERY); query["upper_bounds"][0]["maximum"] = 3
            b = c.update(domain(), query, previous=a["sha256"])
            self.assertEqual(b["certificate"]["reused_stages"], 3)
            self.assertEqual(b["certificate"]["new_expansions"], 0)
            self.assertEqual(b["selection"]["selected"]["values"], [3, 6])
            self.assertEqual(b["delta"]["changed"], [])

    def test_update_invalidates_only_dependent_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            c = L.Controller(d); a = c.update(domain(), QUERY)
            new = domain(); new["groups"][1]["options"][0]["values"] = [2, 2]
            b = c.update(new, QUERY, previous=a["sha256"])
            self.assertEqual(b["certificate"]["reused_stages"], 1)
            self.assertEqual(b["delta"]["changed"], ["group:1", "prefix:1", "prefix:2"])
            self.assertEqual(b["selection"]["selected"], P.choose(P.solve(new), QUERY)["selected"])

    def test_budget_interruption_exposes_no_stale_optimum_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            c = L.Controller(d); a = c.update(domain(), QUERY)
            new = domain(); new["groups"][1]["options"][0]["values"] = [2, 2]
            b = c.update(new, QUERY, previous=a["sha256"], max_expansions=0)
            self.assertEqual(b["status"], "unresolved"); self.assertIsNone(b["selection"])
            self.assertEqual(b["certificate"]["reused_stages"], 1)
            resumed = c.update(new, QUERY, previous=b["sha256"])
            self.assertEqual(resumed["status"], "closed")
            self.assertEqual(resumed["selection"]["selected"], P.choose(P.solve(new), QUERY)["selected"])

    def test_explicit_rollback_recovers_old_route_and_retains_new_revision(self):
        with tempfile.TemporaryDirectory() as d:
            c = L.Controller(d); a = c.update(domain(), QUERY)
            new = domain(); new["groups"][0]["options"][0]["values"] = [10, 10]
            b = c.update(new, QUERY, previous=a["sha256"])
            rollback = L.Controller(d).update(domain(), QUERY, previous=a["sha256"])
            self.assertEqual(rollback["selection"]["selected"], a["selection"]["selected"])
            self.assertEqual(rollback["certificate"]["new_expansions"], 0)
            self.assertEqual(c.read_revision(b["sha256"])["domain_sha256"], b["domain_sha256"])

    def test_changed_measurement_context_disables_prefix_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            c = L.Controller(d); a = c.update(domain(), QUERY)
            new = domain(); new["context"]["population"] = "different"
            b = c.update(new, QUERY, previous=a["sha256"])
            self.assertEqual(b["certificate"]["reused_stages"], 0)

    def test_tampered_revision_and_unsupported_query_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            c = L.Controller(d); a = c.update(domain(), QUERY)
            path = Path(d)/"revisions"/(a["sha256"]+".json")
            value = json.loads(path.read_text()); value["selection"]["selected"]["values"][0] = 0
            path.write_text(json.dumps(value))
            with self.assertRaises(C.IntegrityError): c.read_revision(a["sha256"])
            q = deepcopy(QUERY); q["upper_bounds"][0]["coefficients"] = [-1, 0]
            with self.assertRaises(ValueError): c.update(domain(), q, max_expansions=0)


if __name__ == "__main__":
    unittest.main()
