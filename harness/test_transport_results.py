"""Recompute the table and check its selection protocol without any network access."""
import copy
import json
import unittest

from report_transport import NAMES, OUT, render, validate


class TestResults(unittest.TestCase):
    def test_rebuild(self):
        splits = json.loads((OUT/"cpython.json").read_text())
        self.assertEqual({k: len(v) for k,v in splits.items()}, {"train":48,"dev":12,"test":48})
        self.assertEqual(len({name for split in splits.values() for name in split}), 108)
        self.assertEqual(len({digest for split in splits.values() for digest in split.values()}), 108)
        self.assertEqual((OUT/"RESULTS.md").read_text(), render())

    def test_reject(self):
        for name in NAMES:
            original = json.loads((OUT/f"{name}.json").read_text())
            validate(original)
            bad = copy.deepcopy(original)
            bad["fitting"]["transport"]["selected"] = [.5, 6]
            with self.assertRaises(ValueError):
                validate(bad)
            bad = copy.deepcopy(original)
            bad["test"]["lora"]["nll"].pop()
            with self.assertRaises(ValueError):
                validate(bad)
            bad = copy.deepcopy(original)
            bad["test"]["warp"]["correct"][0] = 97
            with self.assertRaises(ValueError):
                validate(bad)
            bad = copy.deepcopy(original)
            bad["fitting"]["local"]["trainable"] += 1
            with self.assertRaises(ValueError):
                validate(bad)


if __name__ == "__main__":
    unittest.main()
