"""Adversarial tests for expensive GPU resume/replay, without model downloads."""
import json
import os
import tempfile
import unittest
import gpu_gen as G


class BatchSensitive:
    generate = G.LM.generate
    replay = G.LM.replay

    def _batch(self, items, stops, max_new):
        signature = sum(sum(p) for p, _, _ in items)
        return [([signature, len(p)], []) for p, _, _ in items]


class ResumeTests(unittest.TestCase):
    def test_replay_preserves_original_neighbors_and_padding(self):
        lm = BatchSensitive()
        items = [([i + 1] * (1 + i % 4), "greedy", None) for i in range(13)]
        got = lm.generate(items, (), 3, batch=4)
        selected = [0, 5, 12]
        replayed = lm.replay(items, selected, (), 3, batch=4)
        self.assertEqual([got[k] for k in selected], [replayed[k] for k in selected])
        self.assertNotEqual([got[k] for k in selected], lm.generate([items[k] for k in selected], (), 3, batch=4))

    def test_valid_checkpoint_avoids_second_expensive_generation(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "chunk.json")
            rows = [{"index": 2}, {"index": 8}]
            self.assertEqual(G.checkpointed(p, {"batch": 64}, [2, 8], lambda: rows), rows)
            self.assertEqual(G.checkpointed(p, {"batch": 64}, [2, 8], lambda: self.fail("repeated generation")), rows)
            with self.assertRaisesRegex(ValueError, "identity"):
                G.checkpointed(p, {"batch": 32}, [2, 8], lambda: rows)

    def test_missing_duplicate_and_tampered_rows_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "chunk.json")
            with self.assertRaises(ValueError):
                G.checkpointed(p, {}, [2, 8], lambda: [{"index": 2}, {"index": 2}])
            self.assertFalse(os.path.exists(p))
            G.checkpointed(p, {}, [2, 8], lambda: [{"index": 2}, {"index": 8}])
            with open(p) as f:
                data = json.load(f)
            data["rows"][0]["index"] = 9
            with open(p, "w") as f:
                json.dump(data, f)
            with self.assertRaises(ValueError):
                G.checkpointed(p, {}, [2, 8], lambda: [])


if __name__ == "__main__":
    unittest.main()
