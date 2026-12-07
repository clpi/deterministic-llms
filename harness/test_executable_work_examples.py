"""Independent-reference and durable lifecycle checks for executable work."""
import unittest

import executable_work_examples as E


class ExecutableWorkExampleTests(unittest.TestCase):
    def test_independent_procurement_reference_has_exact_tax_and_threshold(self):
        values = {"quantity": 3, "price": [1, 3], "shipping": 0, "tax_rate": [1, 2], "budget": [9, 2]}
        self.assertEqual(E.procurement_reference(values, {"handling_fee": 3}),
                         {"subtotal": 1, "total": [9, 2], "headroom": 0, "approved": 1})
        values["budget"] = 4
        self.assertEqual(E.procurement_reference(values, {"handling_fee": 3})["approved"], 0)

    def test_independent_schedule_reference_handles_release_and_deadline(self):
        values = {"start": 1, "duration_a": 2, "duration_b": [3, 2], "release_b": 10, "deadline": [23, 2]}
        self.assertEqual(E.scheduling_reference(values, {"handoff": 2}),
                         {"first_finish": 3, "second_start": 10, "finish": [23, 2], "slack": 0, "on_time": 1})
        values["release_b"] = 0
        values["deadline"] = 6
        self.assertEqual(E.scheduling_reference(values, {"handoff": 2}),
                         {"first_finish": 3, "second_start": 5, "finish": [13, 2], "slack": [-1, 2], "on_time": 0})

    def test_request_cache_actually_reuses_exact_requests_and_observes_changes(self):
        cache = E.ExactRequestCache()
        contract = E.task_contract("procurement")
        values = E.initial_values("procurement")
        original = cache.answer("procurement", contract, values)
        self.assertEqual(cache.answer("procurement", contract, values), original)
        self.assertEqual((cache.calls, cache.hits), (1, 1))
        values["quantity"] = 2
        self.assertNotEqual(cache.answer("procurement", contract, values), original)
        self.assertEqual((cache.calls, cache.hits), (2, 1))

    def test_two_domains_and_lifecycle_close_against_both_oracles(self):
        report = E.run_examples(updates=3)
        main = report["main_workload"]
        self.assertEqual(main["distinct_requests"], 8)
        self.assertEqual(main["checked_cold_equal_snapshots"], 8)
        self.assertEqual(main["prlm_fixture_provider_calls"], 2)
        self.assertEqual(main["request_cache_fixture_provider_calls"], 8)
        self.assertEqual(main["conventional_program_provider_calls"], 0)
        self.assertEqual(main["initial_fixture_charge"], 6)
        self.assertEqual(main["total_fixture_charge"], 6)
        life = report["lifecycle"]
        self.assertEqual(life["removed_source_status"], "unknown")
        self.assertEqual(life["revoked_authority_status"], "blocked")
        self.assertEqual(life["missing_authority_status"], "unknown")
        self.assertTrue(life["revoked_publication_refused"])
        self.assertTrue(life["unrelated_evidence_unchanged"])
        self.assertEqual(life["contract_revision_new_calls"], 1)
        self.assertEqual(life["revocation_and_source_recovery_new_calls"], 0)
        self.assertEqual(life["all_input_change"]["changed_input_count"], 10)
        self.assertTrue(life["all_input_change"]["every_task_answer_changed"])
        self.assertEqual(life["all_input_change"]["new_provider_calls"], 0)
        self.assertTrue(life["restart_receipts_equal"])
        self.assertTrue(life["replay_equal"])
        self.assertTrue(life["storage_verified"])
        self.assertEqual(report["accounting"]["total_fixture_provider_calls"], 3)
        self.assertEqual(report["accounting"]["matched_request_cache_total_calls"], 11)
        self.assertEqual(report["accounting"]["matched_request_cache_lifecycle_new_calls"], 3)
        self.assertEqual(report["accounting"]["conventional_program_total_provider_calls"], 0)
        self.assertEqual(report["accounting"]["actual_resources"]["spent"], 9)
        self.assertEqual(report["accounting"]["actual_resources"]["held"], 0)

    def test_default_novel_update_sequence_does_not_hide_exact_repeats(self):
        for task in E.REFERENCES:
            values = E.initial_values(task)
            seen = {E.R.canonical(values)}
            for step in range(1, 129):
                values.update(E.update_values(task, step))
                self.assertNotIn(E.R.canonical(values), seen)
                seen.add(E.R.canonical(values))
            self.assertEqual(len(seen), 129)


if __name__ == "__main__":
    unittest.main()
