"""Reject internally contradictory evidence cuts despite self-consistent hashes."""
from copy import deepcopy
import hashlib
import json
import unittest

from incremental_runtime import Registry, Runtime
import residual_search as S


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def receipt_digest(record):
    record["evidence_identity"] = digest({key: record[key] for key in
        ("node_id", "value", "definition", "definition_stamp", "dependencies")})


def certificate_digest(record):
    record["certificate_sha256"] = digest({key: value for key, value in record.items()
                                            if key != "certificate_sha256"})


def change_observed_source(receipt, key, value):
    found = False
    for dependency in receipt["dependencies"]:
        if dependency["kind"] == "read" and dependency["key"] == key:
            dependency["observed_identity"] = canonical({"present": True, "value": value})
            found = True
    if not found:
        raise AssertionError("test fixture does not read the expected source")


def fixture():
    problem = S.Problem("shared-source-contradiction", {"x": [0, 1]}, {"cost": "min"},
        {"metrics": {"cost": ["at", "x", [["read", "t"], ["neg", ["read", "t"]]]]}, "constraints": []})
    search = S.ResidualSearch(Runtime({"t": -1}, {}, S.register(Registry())))
    search.configure(problem, {"mode": "weighted", "weights": {"cost": 1}})
    certificate = search.advance(10)
    assert certificate["selected"] == "c0"
    assert certificate["objective_bounds"] == {"lower": -1, "upper": -1, "gap": 0}
    assert certificate["evaluated_candidates"] == 1
    return search, certificate


class CutConsistencyTests(unittest.TestCase):
    def test_opposite_source_values_cannot_prove_a_single_cut_optimum(self):
        _, original = fixture()
        bad = deepcopy(original)
        # Claim t=1 at the chosen x=0 point and t=-2 at the excluded x=1
        # region. Each expression alone replays, but no single t supports both.
        for region in bad["geometry"]:
            if region["state"] == "split":
                continue
            index = region["box"]["x"][0]
            source_value, cost = (1, 1) if index == 0 else (-2, 2)
            rid = region["id"]
            receipt = bad["bound_receipts"][rid]
            change_observed_source(receipt, "t", source_value)
            receipt["value"]["metrics"]["cost"] = {"lower": cost, "upper": cost}
            bad["region_bounds"][rid] = deepcopy(receipt["value"])
            receipt_digest(receipt)
        for row in bad["rows"]:
            change_observed_source(row["receipt"], "t", 1)
            for result in (row["outcome"], row["result"], row["receipt"]["value"]):
                result["metrics"]["cost"] = 1
            receipt_digest(row["receipt"])
        # Update only the explicit claimed arithmetic; do not call the search
        # implementation's summarizer or verifier to construct the forgery.
        bad["objective_bounds"] = {"lower": 1, "upper": 1, "gap": 0}
        for region in bad["regions"]:
            region["optimistic_score"] = 1 if region["box"]["x"][0] == 0 else 2
        certificate_digest(bad)
        with self.assertRaises(ValueError):
            S.verify_certificate(bad)

    def test_equal_observed_values_cannot_have_different_same_cut_support(self):
        _, original = fixture()
        bad = deepcopy(original)
        receipt = next(iter(bad["bound_receipts"].values()))
        changed = False
        for dependency in receipt["dependencies"]:
            if dependency["kind"] == "read" and dependency["key"] == "t":
                dependency["support_identity"] = "a" * 64
                changed = True
        self.assertTrue(changed)
        receipt_digest(receipt)
        certificate_digest(bad)
        with self.assertRaises(ValueError):
            S.verify_certificate(bad)

    def test_all_reads_must_bind_the_included_problem_source_receipt(self):
        _, original = fixture()
        bad = deepcopy(original)
        computed = list(bad["bound_receipts"].values()) + [row["receipt"] for row in bad["rows"]]
        for receipt in computed:
            for dependency in receipt["dependencies"]:
                if dependency["kind"] == "read" and dependency["key"] == "search/problem":
                    dependency["support_identity"] = "b" * 64
            receipt_digest(receipt)
        # Computed reads now agree with one another, but their common support
        # does not identify the actual included problem fact receipt.
        certificate_digest(bad)
        with self.assertRaises(ValueError):
            S.verify_certificate(bad)

    def test_unsupported_claim_field_is_not_verified(self):
        search, original = fixture()
        self.assertTrue(search.validate_current(original)["current"])
        bad = deepcopy(original)
        bad["universal_model_correctness_established"] = True
        certificate_digest(bad)
        with self.assertRaises(ValueError):
            S.verify_certificate(bad)


if __name__ == "__main__":
    unittest.main()
