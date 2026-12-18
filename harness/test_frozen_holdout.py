"""Held-out labels cannot change fitted policy, comparator or predictions."""
import glob
import os
import tempfile
import unittest
from unittest.mock import patch

import frozen_holdout as H
import stack_score as SS
import test_stack_score as TS
import test_value_fresh as TF
import test_value_verify as TV
import value_certify as K


class FrozenHoldoutTests(unittest.TestCase):
    def test_heldout_gold_is_unavailable_until_the_policy_is_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            TF.fresh_rows(d)
            fresh, verifier, stack = (os.path.join(d, name) for name in ("fresh", "verifier", "stack"))
            for path in glob.glob(os.path.join(fresh, "*.jsonl")):
                os.rename(path, os.path.join(fresh, "fresh-" + os.path.basename(path)))
            TV.verify_rows(fresh, verifier)
            TS.stack_rows(fresh, stack)
            Ps, _ = TS.build(fresh, verifier, stack, "Qwen/Qwen3-1.7B-Base")
            # Exercise the MATH branch that must fit its base inside nested folds.
            for problem in Ps:
                problem.bench = "math"
            Ms = [SS.members(problem, K.BASES["F0"]) for problem in Ps]
            heldout = [i for i, problem in enumerate(Ps) if problem.index % 2]
            frozen, observed_label_reads = [False], []
            for i in heldout:
                original = Ps[i].ok
                def guarded(candidate, original=original, index=i):
                    self.assertTrue(frozen[0], "actual held-out gold accessed before policy freezing")
                    observed_label_reads.append(index)
                    return original(candidate)
                Ps[i].ok = guarded
            original_predict = H.predict_frozen
            def observed_predict(configuration, problems):
                self.assertEqual(observed_label_reads, [])
                prediction = original_predict(configuration, problems)
                self.assertEqual(observed_label_reads, [])
                frozen[0] = True
                return prediction
            with patch.object(H, "predict_frozen", side_effect=observed_predict):
                first = H.evaluate_row(Ps, Ms)
            self.assertGreater(len(observed_label_reads), 0)
            self.assertEqual(len(first["split"]["train_ids"]), 20)
            self.assertEqual(first["test_problems"], 20)
            self.assertFalse(first["fresh_external_confirmation"])
            self.assertTrue(first["configuration_replay_identical"])

            for i in heldout:
                Ps[i].ok = lambda candidate: False
            changed = H.evaluate_row(Ps, Ms)
            self.assertEqual(first["configuration_sha256"], changed["configuration_sha256"])
            self.assertEqual(first["configuration"], changed["configuration"])
            self.assertEqual(first["comparators"]["training_selected_floor"], changed["comparators"]["training_selected_floor"])
            self.assertEqual([p["candidate_key"] for p in first["predictions"]],
                             [p["candidate_key"] for p in changed["predictions"]])
            self.assertGreater(first["correct"]["frozen_decoder"], changed["correct"]["frozen_decoder"])

            def unavailable(candidate):
                raise AssertionError("exported policy attempted to read gold")
            for problem in Ps:
                problem.ok = unavailable
            replay = H.predict_frozen(first["configuration"], [Ps[i] for i in heldout])
            self.assertEqual([p[0] for p in replay], [p["candidate_key"] for p in first["predictions"]])
            with patch.object(H, "implementation_identity", return_value={"different": "revision"}):
                with self.assertRaisesRegex(ValueError, "implementation changed"):
                    H.predict_frozen(first["configuration"], [Ps[i] for i in heldout])

    def test_paired_count_identity(self):
        result = H._paired([True, True, False, False], [True, False, True, False])
        self.assertEqual([result[k] for k in ("a_only_correct", "b_only_correct", "both_correct", "both_incorrect")], [1, 1, 1, 1])
        self.assertEqual(result["accuracy_difference"], 0)
        with self.assertRaises(ValueError):
            H._paired([], [])


if __name__ == "__main__":
    unittest.main()
