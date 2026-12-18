"""Independent population, comparator and evidence-integrity controls."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import executable_relations as E
import executable_relations_benchmark as B
import incremental_runtime as R
from selective_policy import Observation


class Provider:
    max_cost = 8
    cost_unit = "fixture_units"

    def __init__(self, case, revision, direct=False, malformed=False, fenced=False):
        self.case, self.revision, self.direct, self.malformed = case, revision, direct, malformed
        self.fenced = fenced
        self.identity = {"kind": "authored-benchmark-test-fixture", "case": case["id"],
                         "revision": revision, "direct": direct}
        self.calls = 0

    def propose(self, request):
        self.calls += 1
        if self.malformed:
            answer = "not a JSON answer"
        elif self.direct:
            value = B.oracle(B._spec(self.case["family"], self.case["variant"], self.revision),
                             request["inputs"])
            value["result"].reverse()  # A bag's physical row order is not semantics.
            answer = B.canonical(value)
        else:
            answer = B.canonical(B.reference_program(self.case, self.revision))
        if self.fenced:
            answer = "```json\n" + answer + "\n```"
        return Observation(evidence_id="fixture/" + str(self.calls), answer=answer,
                           answer_key=B.digest(answer), consumed_cost=1)


class PopulationTests(unittest.TestCase):
    def test_frozen_population_split_and_hashes(self):
        declaration = json.loads((Path(__file__).resolve().parents[1] /
            "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json").read_text())
        self.assertEqual(B.population_identity(), declaration["population"])
        dev, evaluation, all_cases = B.population("DEV"), B.population("EVAL"), B.population("ALL")
        self.assertEqual((len(dev), len(evaluation), len(all_cases)), (6, 18, 24))
        self.assertFalse({case["id"] for case in dev} & {case["id"] for case in evaluation})
        self.assertTrue(all(case["variant"] == 0 for case in dev))
        self.assertTrue(all(len(case["states"]) == 8 for case in all_cases))
        self.assertEqual(sum(len(case["states"]) for case in evaluation), 144)
        for case in all_cases:
            self.assertEqual([s["revision"] for s in case["states"]], [0] * 7 + [1])
            self.assertNotEqual(B.oracle(B._spec(case["family"], case["variant"], 0), case["states"][-2]["values"]),
                                B.oracle(B._spec(case["family"], case["variant"], 1), case["states"][-1]["values"]))

    def test_oracles_have_hand_calculated_initial_answers(self):
        expected = {
            "orders": [{"group": {"region": "north"}, "count": 1, "sums": {"revenue": 14}},
                       {"group": {"region": "south"}, "count": 1, "sums": {"revenue": 39}}],
            "access": [{"user": "b", "resource": "r2", "level": 3}],
            "events": [{"group": {"team": "a"}, "count": 1, "sums": {"value": 4}},
                       {"group": {"team": "b"}, "count": 1, "sums": {"value": 8}}],
            "reconciliation": [{"key": "b", "amount": 7, "side": "actual"},
                               {"key": "b", "amount": 8, "side": "expected"},
                               {"key": "c", "amount": 10, "side": "expected"}],
            "ranking": [{"id": "b", "score": 20, "cost": 1, "group": "y"}],
            "eligibility": [{"employee": "e1", "project": "p1"}],
        }
        for case in B.population("DEV"):
            self.assertEqual(B.oracle(B._spec(case["family"], 0), case["states"][0]["values"]),
                             {"result": B.encode_rows(expected[case["family"]])})

    def test_all_192_snapshots_agree_with_existing_relational_runtime(self):
        checked = 0
        for case in B.population("ALL"):
            runtime, lowered, revision = None, None, None
            for state in case["states"]:
                if revision != state["revision"]:
                    revision = state["revision"]
                    lowered = E.lower(B.reference_program(case, revision),
                                      {key: key for key in state["values"]}, "check")
                    runtime = R.Runtime(state["values"], lowered["definitions"], E.install(R.Registry()))
                else:
                    runtime.update(state["values"])
                actual = runtime.demand(lowered["root"])
                expected = B.oracle(B._spec(case["family"], case["variant"], revision), state["values"])
                self.assertEqual(actual.value["status"], "eligible")
                self.assertEqual(actual.value["metrics"], expected, (case["id"], state["label"]))
                self.assertEqual(actual.to_record(), runtime.cold(lowered["root"]).to_record())
                checked += 1
        self.assertEqual(checked, 192)

    def test_oracle_multiplicity_and_absence_are_not_sets_everywhere(self):
        values = {"actual": B.encode_rows([{"key": "x", "amount": 3}] * 3),
                  "expected": B.encode_rows([{"key": "x", "amount": 3}])}
        self.assertEqual(B.oracle(B._spec("reconciliation", 0), values), {"result": []})
        values["expected"] = []
        self.assertEqual(B.oracle(B._spec("reconciliation", 0), values)["result"][0]["weight"], 3)
        values = {"orders": B.encode_rows([{"order": "x", "sku": "s", "qty": 3, "region": "n"}] * 2),
                  "prices": B.encode_rows([{"sku": "s", "unit": 5}] * 3)}
        self.assertEqual(B.oracle(B._spec("orders", 0), values)["result"],
            [{"row": {"group": {"region": "n"}, "count": 6, "sums": {"revenue": 90}}, "weight": 1}])

    def test_direct_request_has_no_program_instruction_or_reference_answer(self):
        case = B.population("EVAL")[0]
        request = B.direct_request(case, case["states"][0], "dispatch")
        self.assertEqual(request["inputs"], case["states"][0]["values"])
        self.assertEqual(request["intent"], case["contract"]["intent"])
        self.assertNotIn("reusable relations DAG", request["intent"])
        self.assertNotIn("checker", request)
        self.assertNotIn("expected", request)
        self.assertNotIn("program", request)

    def test_bag_normalization_is_order_independent_and_exact(self):
        value = {"result": [{"row": {"v": 1}, "weight": 1},
                            {"row": {"v": True}, "weight": 2},
                            {"row": {"v": 1}, "weight": 3}]}
        normalized = B.normalize_answer(value)
        self.assertEqual(len(normalized["result"]), 2)
        self.assertEqual(sorted(row["weight"] for row in normalized["result"]), [2, 4])
        for malformed in ({"result": [], "extra": 1}, {"result": [{"row": {}, "weight": True}]},
                          {"result": [{"row": {}, "weight": 0}]}, {"result": [{"row": {}, "weight": -1}]}):
            with self.assertRaises(ValueError):
                B.normalize_answer(malformed)
        with self.assertRaises(ValueError):
            B._strict_json('{"result":[],"result":[]}')

    def test_direct_transport_accepts_only_one_exact_outer_json_fence(self):
        expected = {"result": []}
        for text in ('{"result":[]}', '```json\n{"result":[]}\n```', '```\n{"result":[]}\n```'):
            with self.subTest(text=text):
                self.assertEqual(B._strict_json(text), expected)
        for text in ('Here is the result:\n```json\n{"result":[]}\n```',
                     '```python\n{"result":[]}\n```',
                     '```json\n{"result":[]}\n```\nExplanation.',
                     '```json\n{"result":[]}\n```\n```json\n{"result":[]}\n```',
                     '```json\n{"result":[],"result":[]}\n```',
                     '```json\n{"result":NaN}\n```'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                B._strict_json(text)


class ComparatorTests(unittest.TestCase):
    def test_direct_baseline_receives_the_same_fence_tolerance_as_programs(self):
        case = B.population("EVAL")[0]
        case["states"] = case["states"][:1]
        result = B.run(lambda *args: None,
                       lambda method, current, revision: Provider(current, revision, direct=True, fenced=True),
                       cases=[case], methods=("direct_cache",))
        row = next(row for row in result["records"] if row["method"] == "direct_cache")
        self.assertEqual(row["status"], "ready")
        self.assertTrue(row["correct"])
        self.assertEqual(row["calls"], 1)
        self.assertTrue(result["attempts"][0]["observation"]["answer"].startswith("```json\n"))
        self.assertEqual(result["attempts"][0]["known_consumed_cost"], 1)

    def test_deadline_between_program_attempts_marks_the_final_cell_incomplete(self):
        case = B.population("EVAL")[0]
        case["states"] = case["states"][:1]
        attempts = []
        result = B.run(lambda method, current, revision: Provider(current, revision, malformed=True),
                       lambda *args: None, cases=[case], methods=("retained_repair",),
                       stop_requested=lambda: bool(attempts),
                       on_record=lambda record: attempts.append(record) if record["kind"] == "attempt" else None)
        self.assertEqual(len(result["attempts"]), 1)
        row = next(row for row in result["records"] if row["method"] == "retained_repair")
        self.assertEqual(row["status"], "not_run_deadline")
        self.assertFalse(row["correct"])
        self.assertEqual(row["resource_state"]["fixture_units"]["spent"], 1)
        self.assertEqual(row["resource_state"]["fixture_units"]["held"], 0)
        self.assertEqual(result["summary"]["methods"]["retained_repair"]["not_run_states"], 1)

    def test_no_provider_is_called_after_the_predeclared_deadline(self):
        def forbidden(*args):
            raise AssertionError("provider must not even be constructed")
        case = B.population("EVAL")[0]
        result = B.run(forbidden, forbidden, cases=[case], stop_requested=lambda: True)
        self.assertEqual(result["attempts"], [])
        for method in B.METHODS:
            summary = result["summary"]["methods"][method]
            self.assertEqual(summary["states_total"], 8)
            self.assertEqual(summary["states_correct"], 0)
            self.assertEqual(summary["not_run_states"], 8)
            self.assertEqual(summary["complete_trajectories"], 0)

    def test_direct_cache_uses_real_full_request_hits_and_no_state_nonce(self):
        case = B.population("EVAL")[0]
        case["states"] = [deepcopy(case["states"][0]), deepcopy(case["states"][0])]
        case["states"][1]["label"] = "exact_repeat"
        providers = []
        def factory(method, current, revision):
            provider = Provider(current, revision, direct=True)
            providers.append(provider)
            return provider
        result = B.run(factory, factory, cases=[case], methods=("direct_cache",))
        self.assertEqual(sum(p.calls for p in providers), 1)
        self.assertEqual(result["summary"]["methods"]["direct_cache"]["states_correct"], 2)
        self.assertTrue([r for r in result["records"] if r["method"] == "direct_cache"][-1]["cache_hit"])
        self.assertEqual(result["attempts"][0]["known_consumed_cost"], 1)

    def test_malformed_outputs_are_charged_and_remain_in_every_denominator(self):
        case = B.population("EVAL")[0]
        case["states"] = case["states"][:2]
        result = B.run(lambda *args: None,
                       lambda method, current, revision: Provider(current, revision, direct=True, malformed=True),
                       cases=[case], methods=("direct_cache",))
        summary = result["summary"]["methods"]["direct_cache"]
        self.assertEqual(summary["states_total"], 2)
        self.assertEqual(summary["states_correct"], 0)
        self.assertEqual(summary["provider_calls"], 5)
        self.assertEqual(summary["known_cost_by_unit"], {"fixture_units": 5})
        self.assertEqual(summary["complete_trajectories"], 0)
        self.assertEqual(len(result["attempts"]), 5)
        self.assertTrue(all(r["observation"]["answer"] == "not a JSON answer" for r in result["attempts"]))

    def test_expiring_mid_population_records_unrun_states(self):
        case = B.population("EVAL")[0]
        attempts = []
        result = B.run(lambda *args: None,
                       lambda method, current, revision: Provider(current, revision, direct=True),
                       cases=[case], methods=("direct_cache",),
                       stop_requested=lambda: len(attempts) >= 1,
                       on_record=lambda record: attempts.append(record) if record["kind"] == "attempt" else None)
        summary = result["summary"]["methods"]["direct_cache"]
        self.assertEqual(summary["states_correct"], 1)
        self.assertEqual(summary["states_total"], 8)
        self.assertEqual(summary["not_run_states"], 7)
        self.assertEqual(summary["provider_calls"], 1)

    def test_all_program_controls_use_work_and_maintain_exact_accounting(self):
        case = B.population("EVAL")[0]
        result = B.run(lambda method, current, revision: Provider(current, revision),
                       lambda method, current, revision: Provider(current, revision, direct=True),
                       cases=[case])
        for method in B.METHODS:
            summary = result["summary"]["methods"][method]
            self.assertEqual(summary["states_correct"], 8, (method, result["records"]))
            self.assertEqual(summary["complete_trajectories"], 1)
            self.assertEqual(summary["provider_calls"], 8 if method == "direct_cache" else 2)
            self.assertEqual(summary["known_consumed_cost"], summary["provider_calls"])
        self.assertEqual(len(result["attempts"]), 14)
        self.assertEqual(len(result["lifecycle"]), 3)
        for lifecycle in result["lifecycle"]:
            self.assertTrue(lifecycle["replay_equal"])
            self.assertTrue(lifecycle["restart_equal"])
            self.assertEqual(lifecycle["resource_state"]["fixture_units"]["spent"], 2)
            self.assertEqual(lifecycle["resource_state"]["fixture_units"]["held"], 0)
        for comparison in result["summary"]["retained_repair_comparisons"].values():
            self.assertEqual(comparison["unit"], "whole contract trajectory")
            self.assertEqual(comparison["paired_accuracy_difference"], 0)


if __name__ == "__main__":
    unittest.main()
