import tempfile
from pathlib import Path
import unittest

import replay_adaptive_math as R
from test_adaptive_math import calibration


class ReplayTests(unittest.TestCase):
    def test_evaluation_gold_is_unreachable_and_whole_family_is_retained(self):
        class NoGold(dict):
            def __getitem__(self, key):
                if key == "gold":
                    raise AssertionError("gold consulted")
                return super().__getitem__(key)
        row = NoGold(index=1, methods={c + "-8": {"answers": [None] * 8,
                         "paths": [[1, 2, 3]] * 8} for c in ("cot", "pal")},
                     conf={c + "-8": [{}] * 8 for c in ("cot", "pal")})
        stats = {}
        values = list(R.records([row], calibration(), stats, comparison_factory=lambda: None))
        self.assertEqual(len(values), 24)
        self.assertEqual(len(stats), 24)
        self.assertTrue(all(v["decision"]["status"] == "abstained" for v in values))

    def test_existing_historical_directory_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "nonexistent"):
                R.replay("unused", "unused", directory)

    def test_out_of_scope_population_is_rejected_before_io(self):
        for limit in (0, 501, True):
            with self.assertRaises(ValueError):
                R.replay("unused", "unused", "unused", limit)


if __name__ == "__main__":
    unittest.main()
