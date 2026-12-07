"""Independent arithmetic and data-barrier checks for residual examples."""
import copy
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import residual_examples as E


BUNDLE = E.ROOT / "out/value/math-gpu-cascade"


class ExampleTests(unittest.TestCase):
    def test_binary_family_matches_independent_enumeration_at_small_size(self):
        result = E.trillion_example(8)
        certificate = result["run"]["certificate"]
        names = sorted(certificate["problem"]["factors"])
        oracle = E.finite_oracle(certificate["problem"]["factors"], {"cost": "min"},
            lambda a: {"cost": sum(a.values()) + a[names[0]] * a[names[-1]]},
            {"mode": "weighted", "weights": {"cost": 1}})
        self.assertTrue(E._match_oracle(certificate, oracle))
        self.assertEqual(result["run"]["summary"]["progress"], {"splits": 8, "points": 1})
        self.assertEqual(result["run"]["summary"]["covered_candidates"], 255)
        self.assertEqual(oracle["enumerated_candidates"], 256)
        self.assertTrue(result["run"]["audit"]["verified"])
        self.assertGreater(result["run"]["runtime_stats_delta"]["input_reads"], 0)

    def test_context_route_retraction_and_correction_match_oracles(self):
        result = E.context_route_example()
        phases = result["phases"]
        self.assertEqual([p["run"]["summary"]["metrics"]["cost"] for p in phases], [4, 101, 21, 4])
        self.assertEqual(phases[0]["run"]["summary"]["assignment"], {"context": "full", "route": "fast"})
        self.assertEqual(phases[1]["run"]["summary"]["assignment"], {"context": "summary", "route": "careful"})
        self.assertEqual(phases[1]["run"]["summary"]["progress"]["splits"],
                         phases[0]["run"]["summary"]["progress"]["splits"])
        self.assertEqual(phases[2]["run"]["summary"]["progress"], phases[1]["run"]["summary"]["progress"])
        self.assertTrue(all(p["run"]["audit"]["verified"] for p in phases))

    def test_query_reuse_and_opaque_fallback_are_measured(self):
        reweighted = E.reweight_example()["phases"]
        self.assertEqual([p["run"]["summary"]["assignment"]["route"] for p in reweighted], ["a", "c", "b"])
        self.assertEqual(reweighted[1]["run"]["runtime_stats_delta"]["evaluator_calls"], 0)
        opaque = E.opaque_example()
        self.assertFalse(opaque["partial"]["summary"]["selected_value_exact"])
        self.assertEqual(opaque["complete"]["summary"]["metrics"], {"cost": -9})
        self.assertEqual(opaque["complete"]["summary"]["evaluated_candidates"], 9)
        measured = sum(opaque[k]["runtime_stats_delta"]["operator_work"].get("examples.opaque_points", 0)
                       for k in ("partial", "complete"))
        self.assertEqual(measured, 9)

    def test_frozen_hf_lowering_uses_only_manifest_contract_and_dev_domain(self):
        original = Path.read_bytes
        opened = []
        def allowed(path):
            self.assertIn(path.name, ("MANIFEST.json", "CONTRACT.json", "DOMAIN.json"))
            opened.append(path.name)
            return original(path)
        with patch.object(Path, "read_bytes", allowed):
            problem, facts, metadata = E.load_hf_dev(BUNDLE)
        self.assertEqual(set(opened), {"MANIFEST.json", "CONTRACT.json", "DOMAIN.json"})
        self.assertEqual(len(problem.factors), 7)
        self.assertTrue(all(len(options) == 38 for options in problem.factors.values()))
        self.assertEqual(metadata["development_questions"], 250)
        self.assertEqual(metadata["strong_DEV"], {"generated_tokens": 321237, "errors": 24, "abstentions": 9})
        self.assertEqual(metadata["score_weights"], {"generated_tokens": 250, "errors": 10, "abstentions": 1})
        self.assertEqual(metadata["strong_DEV_score"], 80309499)
        self.assertTrue(all(type(value) is int and value >= 0 for value in facts.values()))
        self.assertFalse(metadata["new_accuracy_claim"])

    def test_dev_scalar_order_matches_exact_lex_order_under_declared_constraints(self):
        _, _, metadata = E.load_hf_dev(BUNDLE)
        e, a = metadata["strong_DEV"]["errors"], metadata["strong_DEV"]["abstentions"]
        weights = metadata["score_weights"]
        points = list(itertools.product((0, 1, 2), range(e + 1), range(a + 1)))
        weighted = sorted(points, key=lambda p: sum(weights[m] * value for m, value in zip(E.HF_METRICS, p)))
        self.assertEqual(weighted, sorted(points))
        # A token increment dominates the greatest legal errors/abstentions tail.
        self.assertGreater(weights["generated_tokens"], e * weights["errors"] + a)

    def test_hf_nomination_is_evaluated_without_assuming_optimality(self):
        result = E.hf_dev_example(BUNDLE, max_work=0, max_seconds=1)
        summary = result["run"]["summary"]
        self.assertEqual(summary["total_candidates"], 38 ** 7)
        self.assertEqual(summary["evaluated_candidates"], 1)
        self.assertEqual(result["selected_DEV_counts"], {"generated_tokens": 321237, "errors": 24, "abstentions": 9})
        self.assertEqual(summary["metrics"], {"dev_lex_score": 80309499})
        self.assertFalse(result["incumbent_nomination"]["submitted_metrics"])
        if summary["selected_value_exact"]:
            self.assertEqual(summary["objective_bounds"]["gap"], 0)
        else:
            self.assertGreater(summary["unresolved_candidates"], 0)
        self.assertEqual(result["work_steps_executed"], 0)
        self.assertFalse(result["test_outcomes_used"])

    def test_hf_rejects_changed_bytes_and_semantically_invalid_dev_tables(self):
        files = {name: (BUNDLE / name).read_bytes() for name in ("MANIFEST.json", "DOMAIN.json", "CONTRACT.json")}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, data in files.items():
                (folder / name).write_bytes(data)
            (folder / "DOMAIN.json").write_bytes(files["DOMAIN.json"] + b" ")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                E.load_hf_dev(folder)
            mutations = (
                lambda d: d["groups"][0]["options"][0]["values"].__setitem__(1, -1),
                lambda d: d["groups"][0]["options"][0]["values"].__setitem__(1, 999),
                lambda d: d["groups"][0]["options"][0]["payload"]["population_ids"].__setitem__(0, "math500:1:test/algebra/1.json"),
                lambda d: d["groups"][0]["options"].pop(),
            )
            for mutate in mutations:
                domain = json.loads(files["DOMAIN.json"])
                mutate(domain)
                changed = json.dumps(domain).encode()
                manifest = json.loads(files["MANIFEST.json"])
                manifest["outputs"]["DOMAIN.json"] = hashlib.sha256(changed).hexdigest()
                (folder / "DOMAIN.json").write_bytes(changed)
                (folder / "MANIFEST.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    E.load_hf_dev(folder)


if __name__ == "__main__":
    unittest.main()
