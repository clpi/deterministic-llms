"""Run the complete custom-problem path with injected CPU backends."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import hybrid_live as L
import selective_policy as S


class FakeLM:
    def __init__(self, outputs):
        self.outputs, self.calls = iter(outputs), []

    def encode(self, text):
        return [ord(c) for c in text]

    def generate(self, items, stops, max_new, batch):
        self.calls.append((items, max_new, batch))
        self.last = next(self.outputs)
        return [([1] * 100, [])]

    def decode(self, tokens):
        return self.last


class LiveTests(unittest.TestCase):
    def test_small_acceptance_does_not_load_strong_backend(self):
        lm = FakeLM([r"\boxed{42}"] * 3)
        factory = Mock(side_effect=AssertionError("strong backend must stay unloaded"))
        with tempfile.TemporaryDirectory() as out:
            result = L.solve("What is6times7?", "p", out,
                             small_loader=lambda: (lm, {"fake": True}), strong_factory=factory)
            self.assertEqual(result["decision"]["answer"], "42")
            self.assertEqual(result["decision"]["consumed_cost"], 300)
            self.assertEqual(len(list((Path(out) / "small").glob("call-*.json"))), 3)
            self.assertEqual(json.loads((Path(out) / "RESULT.json").read_text())["sha256"], result["sha256"])
        factory.assert_not_called()

    def test_escalation_retains_full_small_and_strong_cost(self):
        lm = FakeLM([r"\boxed{1}", r"\boxed{2}", r"\boxed{3}", r"\boxed{4}", r"\boxed{5}", r"\boxed{6}"])
        factory = Mock(return_value=S.Action("p:strong", 8192,
                    lambda: S.Observation("p:strong", "42", "42", 1234)))
        with tempfile.TemporaryDirectory() as out:
            result = L.solve("What is6times7?", "p", out,
                             small_loader=lambda: (lm, {"fake": True}), strong_factory=factory)
            self.assertEqual(result["decision"]["origin"], "strong")
            self.assertEqual(result["decision"]["consumed_cost"], 1834)
            self.assertEqual(result["small_observation_count"], 6)
        factory.assert_called_once()

    def test_strong_only_never_loads_small_model(self):
        loader = Mock(side_effect=AssertionError("unused model loaded"))
        factory = lambda request, path: S.Action("p:strong", 8192,
                              lambda: S.Observation("p:strong", "a", "a", 2))
        with tempfile.TemporaryDirectory() as out:
            result = L.solve("A problem", "p", out, mode="strong_only", small_loader=loader, strong_factory=factory)
            self.assertEqual(result["decision"]["consumed_cost"], 2)
        loader.assert_not_called()

    def test_preserves_prior_results(self):
        with tempfile.TemporaryDirectory() as out:
            (Path(out) / "important.txt").write_text("retain")
            with self.assertRaises(ValueError):
                L.solve("A problem", "p", out)
            self.assertEqual((Path(out) / "important.txt").read_text(), "retain")

    def test_incremental_warm_run_skips_both_model_loaders(self):
        lm = FakeLM([r"\boxed{42}"] * 3)
        loader = Mock(return_value=(lm, {"fake": True}))
        factory = Mock(side_effect=AssertionError("strong should remain lazy"))
        with tempfile.TemporaryDirectory() as d:
            cold = L.solve("What is 6 times 7?", "p", Path(d)/"cold", small_loader=loader,
                strong_factory=factory, cache_path=Path(d)/"cache.db", cache_namespace="cpu-control-v1")
            warm = L.solve("What is 6 times 7?", "p", Path(d)/"warm", small_loader=loader,
                strong_factory=factory, cache_path=Path(d)/"cache.db", cache_namespace="cpu-control-v1")
            self.assertEqual(cold["decision"], warm["decision"])
            self.assertEqual(cold["incremental_reuse"]["new_consumed_cost"], 300)
            self.assertEqual(warm["incremental_reuse"]["new_consumed_cost"], 0)
            self.assertEqual(warm["incremental_reuse"]["hits"], 3)
            retained = json.loads(next((Path(d)/"warm/cache").glob("*.json")).read_text())
            self.assertIn("output_tokens", retained["retained_observation"]["observation"]["raw"])
        loader.assert_called_once(); factory.assert_not_called()

    def test_prompt_overflow_never_reaches_model_generation(self):
        lm = FakeLM([])
        with tempfile.TemporaryDirectory() as d:
            cheap = L.LazySmallCoT("a long problem", "p", d,
                    loader=lambda: (lm, {"max_context_tokens": 512}))
            with self.assertRaisesRegex(ValueError, "context window"):
                next(cheap.actions()).execute()
        self.assertEqual(lm.calls, [])


if __name__ == "__main__":
    unittest.main()
