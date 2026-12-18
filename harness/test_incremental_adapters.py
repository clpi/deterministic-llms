"""Existing selective-policy semantics through tracked live computation."""
from dataclasses import asdict
import unittest

import incremental_adapters as A
import incremental_runtime as R
import selective_policy as S


def observation(index, key="x", cost=1):
    return asdict(S.Observation(f"evidence:{index}", key, {"answer": key}, cost))


def fixture(keys=("x", "x", "y", "y"), bounds=None, policy=None):
    p = policy or S.Policy("two-votes", 20)
    facts = {"policy": asdict(p), "actions": [
        {"action_id": f"action:{i}", "worst_case_cost": (bounds or [3] * len(keys))[i],
         "observation_key": f"observation:{i}"} for i in range(len(keys))]}
    facts.update({f"observation:{i}": observation(i, key) for i, key in enumerate(keys)})
    return facts


def runtime(facts):
    return R.Runtime(facts, {"decision": R.Definition(A.SELECTIVE_OP, A.SELECTIVE_VERSION,
                                                      {"policy": "policy", "actions": "actions"})},
                     A.install(R.Registry()), scope="recorded-experiment")


def direct(facts):
    def actions():
        for entry in facts["actions"]:
            def execute(key=entry["observation_key"]):
                return S.Observation(**facts[key])
            yield S.Action(entry["action_id"], entry["worst_case_cost"], execute)
    value = asdict(S.decide(actions(), S.Policy(**facts["policy"])))
    value["evidence_ids"] = list(value["evidence_ids"])
    value["action_ids"] = list(value["action_ids"])
    return value


class AdapterTests(unittest.TestCase):
    def test_exact_existing_decision_and_logical_cost_preserved(self):
        facts = fixture()
        rt = runtime(facts)
        result = rt.demand("decision")
        self.assertEqual(result.value, direct(facts))
        self.assertEqual(result.value["consumed_cost"], 2)
        self.assertEqual(result.value["evidence_ids"], ["evidence:0", "evidence:1"])
        self.assertEqual([d.key for d in result.dependencies],
                         ["policy", "actions", "observation:0", "observation:1"])
        self.assertTrue(all(d.observe == "evidence" for d in result.dependencies))

    def test_future_unused_observation_change_runs_zero_evaluators(self):
        rt = runtime(fixture())
        before = rt.demand("decision")
        rt.reset_stats()
        rt.update({"observation:2": {"gold": "must not read", "cost": "unknown"}})
        after = rt.demand("decision")
        self.assertEqual(after.value, before.value)
        self.assertEqual(after.evidence_identity, before.evidence_identity)
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        self.assertEqual(rt.stats["input_reads"], 0)

    def test_earlier_observation_change_extends_only_required_prefix(self):
        facts = fixture()
        rt = runtime(facts)
        rt.demand("decision")
        facts["observation:0"] = observation(0, "y")
        rt.update({"observation:0": facts["observation:0"]})
        after = rt.demand("decision")
        self.assertEqual(after.value, direct(facts))
        self.assertEqual(after.value["answer_key"], "y")
        self.assertEqual(after.value["consumed_cost"], 3)
        self.assertIn("observation:2", [d.key for d in after.dependencies])
        self.assertNotIn("observation:3", [d.key for d in after.dependencies])

    def test_unaffordable_head_is_not_skipped_for_cheap_future(self):
        facts = fixture(("x", "x", "x"), [1, 10, 1], S.Policy("strict", 5))
        rt = runtime(facts)
        result = rt.demand("decision")
        self.assertEqual(result.value, direct(facts))
        self.assertEqual(result.value["reason"], "budget_guard")
        self.assertEqual(result.value["action_ids"], ["action:0"])
        self.assertNotIn("observation:1", [d.key for d in result.dependencies])
        self.assertNotIn("observation:2", [d.key for d in result.dependencies])

    def test_changed_policy_replays_against_current_thresholds(self):
        facts = fixture(("x", "x", "x"))
        rt = runtime(facts)
        old = rt.demand("decision")
        facts["policy"]["min_votes"] = 3
        rt.update({"policy": facts["policy"]})
        new = rt.demand("decision")
        self.assertEqual(new.value, direct(facts))
        self.assertEqual(new.value["support"], 3)
        self.assertNotEqual(old.value["policy_sha256"], new.value["policy_sha256"])

    def test_missing_observation_is_tracked_bounded_error_then_recovers(self):
        facts = fixture(("x",), [3], S.Policy("single", 3, min_votes=1))
        del facts["observation:0"]
        rt = runtime(facts)
        failed = rt.demand("decision")
        self.assertEqual(failed.value, direct(facts))
        self.assertEqual(failed.value["consumed_cost"], 3)
        self.assertEqual(failed.value["evidence_ids"], ["error:action:0"])
        self.assertIn("observation:0", [d.key for d in failed.dependencies])
        facts["observation:0"] = observation(0)
        rt.update({"observation:0": facts["observation:0"]})
        recovered = rt.demand("decision")
        self.assertEqual(recovered.value, direct(facts))
        self.assertEqual(recovered.value["status"], "accepted")
        self.assertEqual(recovered.value["consumed_cost"], 1)

    def test_malformed_record_becomes_existing_bounded_error(self):
        facts = fixture(("x",), [3], S.Policy("single", 3, min_votes=1))
        facts["observation:0"] = {"unexpected": "record"}
        result = runtime(facts).demand("decision").value
        self.assertEqual(result, direct(facts))
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["consumed_cost"], 3)

    def test_duplicate_evidence_is_rejected_by_existing_runner(self):
        facts = fixture(("x", "x"))
        facts["observation:1"]["evidence_id"] = "evidence:0"
        with self.assertRaisesRegex(ValueError, "duplicate evidence"):
            direct(facts)
        with self.assertRaisesRegex(ValueError, "duplicate evidence"):
            runtime(facts).demand("decision")

    def test_duplicate_executed_action_is_rejected_by_existing_runner(self):
        facts = fixture(("x", "x"))
        facts["actions"][1]["action_id"] = "action:0"
        with self.assertRaisesRegex(ValueError, "duplicate action"):
            runtime(facts).demand("decision")

    def test_reported_cost_overrun_remains_a_contract_failure(self):
        facts = fixture(("x",), [3], S.Policy("single", 9, min_votes=1))
        facts["observation:0"]["consumed_cost"] = 4
        with self.assertRaisesRegex(ValueError, "cost cap"):
            runtime(facts).demand("decision")

    def test_zero_budget_and_action_limit_do_not_read_future_observations(self):
        for policy, expected in ((S.Policy("zero", 0), []),
                                 (S.Policy("one", 9, max_actions=1), ["observation:0"])):
            rt = runtime(fixture(policy=policy))
            result = rt.demand("decision")
            reads = [d.key for d in result.dependencies if d.key.startswith("observation:")]
            self.assertEqual(reads, expected)

    def test_observation_reassertion_updates_evidence_without_new_vote(self):
        facts = fixture()
        rt = runtime(facts)
        old = rt.demand("decision")
        rt.reset_stats()
        rt.update({"observation:0": facts["observation:0"]})
        new = rt.demand("decision")
        self.assertEqual(new.value, old.value)
        self.assertNotEqual(new.evidence_identity, old.evidence_identity)
        self.assertEqual(rt.stats["evaluator_calls"], 1)

    def test_label_metadata_not_admitted_and_observation_labels_count_as_error(self):
        facts = fixture()
        facts["policy"]["gold"] = "x"
        with self.assertRaises(R.ContractError):
            runtime(facts).demand("decision")
        facts = fixture()
        facts["actions"][3]["correctness"] = True
        with self.assertRaises(R.ContractError):
            runtime(facts).demand("decision")
        facts = fixture(("x",), [3], S.Policy("single", 3, min_votes=1))
        facts["observation:0"]["gold"] = "x"
        result = runtime(facts).demand("decision").value
        self.assertEqual(result["evidence_ids"], ["error:action:0"])
        self.assertEqual(result["consumed_cost"], 3)

    def test_missing_status_uses_existing_observation_default(self):
        facts = fixture()
        del facts["observation:0"]["status"]
        rt = runtime(facts)
        self.assertEqual(rt.demand("decision").value, direct(facts))

    def test_nonpositive_bounds_and_wrong_parameters_refused(self):
        facts = fixture()
        facts["actions"][0]["worst_case_cost"] = True
        with self.assertRaises(R.ContractError):
            runtime(facts).demand("decision")
        rt = runtime(fixture())
        rt.update(definitions={"decision": R.Definition(A.SELECTIVE_OP, A.SELECTIVE_VERSION,
                                                         {"policy": "policy", "actions": "actions", "gold": "x"})})
        with self.assertRaises(R.ContractError):
            rt.demand("decision")

    def test_restore_and_cold_replay_agree_exactly(self):
        rt = runtime(fixture())
        rt.demand("decision")
        rt.update({"observation:0": observation(0, "y")})
        self.assertEqual(rt.demand("decision").to_record(), rt.cold("decision").to_record())


if __name__ == "__main__":
    unittest.main()
