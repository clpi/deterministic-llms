"""Adversarial tests for expensive GPU resume/replay, without model downloads."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch
import gpu_gen as G


class BatchSensitive:
    generate = G.LM.generate
    replay = G.LM.replay

    def _batch(self, items, stops, max_new):
        signature = sum(sum(p) for p, _, _ in items)
        return [([signature, len(p)], []) for p, _, _ in items]


class ResumeTests(unittest.TestCase):
    def test_long_prompt_memory_plan_preserves_each_item_once(self):
        items = [([1] * length, "greedy", None) for length in ([4000] * 20 + [100] * 60)]
        plan = list(G.batch_plan(items, 512, 64))
        self.assertEqual(sorted(i for block in plan for i in block), list(range(len(items))))
        for block in plan:
            self.assertLessEqual(len(block) * (max(len(items[i][0]) for i in block) + 512), G.MAX_BATCH_POSITIONS)
        lm = BatchSensitive()
        got = lm.generate(items, (), 512, 64)
        replay = lm.replay(items, [0, 19, 40], (), 512, 64)
        self.assertEqual([got[i] for i in replay], list(replay.values()))

    def test_invalid_numeric_answer_does_not_poison_checkpoint(self):
        def finish(lm, p):
            p.answer = float("inf")
        paths = G.finish_all(None, [[1]], finish)
        self.assertIsNone(paths[0].answer)
        self.assertTrue(paths[0].invalid_numeric_answer)
        self.assertIsInstance(G.digest({"answer": paths[0].answer}), str)

    def test_invalid_request_rejected_before_model_download(self):
        with patch.object(G.LM, "hub", side_effect=AssertionError("download called")):
            with self.assertRaises(ValueError):
                G.run_model("unknown/model", "/tmp/prlm-unused", batch=0)
            with self.assertRaises(ValueError):
                G.plan("unknown/model")
            with self.assertRaises(ValueError):
                G.bench_spec("unknown-benchmark")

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
