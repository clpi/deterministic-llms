"""Composition controls for the actual public interfaces across the shared graph."""
import unittest

from reactive_examples import information_example, joint_example


class IntegrationTests(unittest.TestCase):
    def test_information_has_contingent_value_without_clairvoyance(self):
        result = information_example()["cases"]
        self.assertEqual(result["no_measurement"]["metrics"], {"cost": 5})
        self.assertEqual(result["perfect"]["metrics"], {"cost": 1})
        self.assertEqual(result["perfect"]["selected"], "inspect")
        self.assertEqual(result["noisy_75_percent"]["metrics"], {"cost": [7, 2]})
        self.assertNotEqual(result["uninformative"]["selected"], "inspect")
        self.assertEqual(result["uninformative"]["metrics"], {"cost": 5})

    def test_live_evidence_to_action_to_feedback_and_replay(self):
        result = joint_example()
        self.assertEqual(result["initial"]["action"], {"operation": "inspect"})
        self.assertEqual(result["initial"]["status"], "allow")
        self.assertEqual(result["conflicted"]["knowledge"], "both")
        self.assertEqual(result["conflicted"]["status"], "unknown")
        self.assertTrue(result["dispatch_blocked"])
        self.assertEqual(result["recovered"]["status"], "allow")
        self.assertEqual(result["unknown_completion_holds"]["calls"]["held"], 1)
        self.assertEqual(result["settled"]["calls"], {"capacity": 2, "spent": 1, "held": 0, "available": 1})
        self.assertEqual(result["next_action"], "respond-left")
        self.assertTrue(result["replay_equal"])
        self.assertTrue(result["all_current_receipts_equal_cold"])
        self.assertEqual(result["remote_calls"], 0)


if __name__ == "__main__":
    unittest.main()
