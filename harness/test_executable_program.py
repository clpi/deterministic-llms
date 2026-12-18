"""Executable reuse, independent arithmetic oracles, and admission attacks."""
from copy import deepcopy
from fractions import Fraction
import random
import unittest
from unittest.mock import patch

import executable_program as E
import incremental_policy as P
import incremental_runtime as R
import residual_bounds as B


def fixture(program, facts=None, bindings=None, namespace="work"):
    bindings = {name: name for name in (facts or {})} if bindings is None else bindings
    lowered = E.lower(program, bindings, namespace)
    registry = E.install(R.Registry())
    return R.Runtime(facts or {}, lowered["definitions"], registry), lowered, registry


def program(expression, constraints=None):
    return {"metrics": {"answer": expression}, "constraints": constraints or []}


def exact(value):
    return {"status": "eligible", "metrics": {"answer": P.encoded(value)}, "reasons": []}


class ExecutableProgramTests(unittest.TestCase):
    def test_parameterized_fraction_oracle_over_unseen_inputs(self):
        # The expected calculation does not call the residual interpreter or
        # generated DAG. Positive/negative fractional coefficients vary on each
        # query, so replaying an admitted example answer cannot pass.
        expression = ["sub", ["mul", ["add", ["read", "x"], ["read", "y"]],
                              ["read", "scale"]], ["neg", ["read", "bias"]]]
        runtime, lowered, _ = fixture(program(expression), bindings={k: k for k in ("x", "y", "scale", "bias")})
        rng = random.Random(0xE7EC)
        for _ in range(120):
            values = {name: Fraction(rng.randint(-100, 100), rng.randint(1, 31))
                      for name in ("x", "y", "scale", "bias")}
            runtime.update({name: P.encoded(value) for name, value in values.items()})
            expected = (values["x"] + values["y"]) * values["scale"] + values["bias"]
            self.assertEqual(runtime.demand(lowered["root"]).value, exact(expected))

    def test_independent_min_max_and_predicate_oracle(self):
        expression = ["if", ["and", ["le", ["read", "x"], ["read", "y"]],
                            ["not", ["eq", ["read", "x"], ["lit", 0]]]],
                      ["min", ["read", "x"], ["read", "y"]],
                      ["max", ["read", "x"], ["read", "y"]]]
        runtime, lowered, _ = fixture(program(expression), bindings={"x": "x", "y": "y"})
        for x in range(-4, 5):
            for y in range(-3, 4):
                runtime.update({"x": x, "y": y})
                expected = min(x, y) if x <= y and x != 0 else max(x, y)
                self.assertEqual(runtime.demand(lowered["root"]).value, exact(expected))

    def test_laziness_absence_and_dynamic_new_branch_dependencies(self):
        source = program(["if", ["lt", ["read", "choose"], ["lit", 0]],
                          ["read", "left"], ["read", "right"]])
        runtime, lowered, _ = fixture(source, {"choose": -1, "left": 9, "right": "malformed"})
        self.assertEqual(runtime.demand(lowered["root"]).value, exact(9))
        runtime.reset_stats()
        runtime.update({"right": {"wrong": 1}})
        self.assertEqual(runtime.demand(lowered["root"]).value, exact(9))
        self.assertEqual(runtime.stats["evaluator_calls"], 0)
        runtime.update({"choose": 1}, remove=["right"])
        self.assertEqual(runtime.demand(lowered["root"]).value,
                         {"status": "unknown", "metrics": {}, "reasons": ["metric-not-exact:answer"]})
        runtime.update({"right": [11, 3]})
        self.assertEqual(runtime.demand(lowered["root"]).value, exact(Fraction(11, 3)))
        runtime.update({"left": "still unread"})
        self.assertEqual(runtime.demand(lowered["root"]).value, exact(Fraction(11, 3)))

    def test_predicates_and_constraints_skip_malformed_unused_sources(self):
        malformed = ["eq", ["read", "bad"], ["lit", 0]]
        cases = [
            program(["read", "bad"], [["and", ["bool", False], malformed]]),
            program(["lit", 8], [["or", ["bool", True], malformed]]),
            program(["read", "bad"], [["bool", None], ["bool", False], malformed]),
        ]
        for source in cases:
            with self.subTest(source=source):
                runtime, lowered, _ = fixture(source, {"bad": {"not": "numeric"}})
                expected = exact(8) if source is cases[1] else {
                    "status": "ineligible", "metrics": {}, "reasons": ["constraint-false"]}
                self.assertEqual(runtime.demand(lowered["root"]).value, expected)

    def test_unknowns_ranges_and_whole_interpreter_agree(self):
        expressions = [
            ["if", ["bool", None], ["read", "x"], ["read", "y"]],
            ["mul", ["read", "x"], ["neg", ["read", "y"]]],
            ["max", ["read", "x"], ["read", "y"]],
            ["if", ["or", ["lt", ["read", "x"], ["read", "y"]], ["bool", None]],
             ["lit", 6], ["lit", 6]],
        ]
        for expression in expressions:
            for facts in ({}, {"x": None}, {"x": {"range": [-2, 4]}, "y": [7, 2]},
                          {"x": 2, "y": 2}, {"x": {"range": [3, 3]}, "y": -1}):
                source = program(expression, [["le", ["read", "x"], ["lit", 3]]])
                with self.subTest(expression=expression, facts=facts):
                    runtime, lowered, _ = fixture(source, facts, {"x": "x", "y": "y"})
                    expected = B.point_outcome(source, {}, {}, facts.__getitem__)
                    self.assertEqual(runtime.demand(lowered["root"]).value, expected)

    def test_shared_subexpression_and_unrelated_edit_reuse(self):
        shared = ["mul", ["read", "x"], ["read", "x"]]
        source = {"metrics": {"a": ["add", shared, ["read", "y"]],
                               "b": ["sub", shared, ["read", "z"]]}, "constraints": []}
        runtime, lowered, _ = fixture(source, {"x": 3, "y": 4, "z": 5})
        self.assertEqual(len([d for d in lowered["definitions"].values()
                              if d.op == E.NUMBER_OP and d.params["expression"][0] == "mul"]), 1)
        runtime.demand(lowered["root"])
        shared_key = next(k for k, d in lowered["definitions"].items()
                          if d.op == E.NUMBER_OP and d.params["expression"][0] == "mul")
        runtime.reset_stats()
        runtime.update({"y": 10})
        result = runtime.demand(lowered["root"]).value
        self.assertEqual(result["metrics"], {"a": 19, "b": 4})
        self.assertNotIn(shared_key, runtime.stats["by_node"])
        self.assertEqual(runtime.stats["evaluator_calls"], 3)  # y read, a add, result
        runtime.reset_stats()
        runtime.update({"unrelated": [123, 7]})
        self.assertEqual(runtime.demand(lowered["root"]).value, result)
        self.assertEqual(runtime.stats["evaluator_calls"], 0)

    def test_restart_recomputes_and_preserves_new_input_behavior(self):
        source = program(["mul", ["read", "x"], ["read", "x"]])
        runtime, lowered, registry = fixture(source, {"x": 7})
        runtime.demand(lowered["root"])
        snapshot = runtime.export()
        restored = R.Runtime.restore(snapshot, registry)
        self.assertEqual(restored.demand(lowered["root"]).value, exact(49))
        self.assertGreater(restored.stats["evaluator_calls"], 0)
        restored.update({"x": 13})
        self.assertEqual(restored.demand(lowered["root"]).value, exact(169))
        self.assertEqual(restored.cold(lowered["root"]).value, exact(169))

    def test_program_edits_replace_stable_root_and_preserve_shared_nodes(self):
        source = program(["add", ["read", "x"], ["lit", 1]])
        runtime, first, _ = fixture(source, {"x": 4})
        runtime.demand(first["root"])
        second = E.lower(program(["mul", ["read", "x"], ["lit", 1]]), {"x": "x"}, "work")
        self.assertEqual(first["root"], second["root"])
        shared = set(first["nodes"]) & set(second["nodes"]) - {first["root"]}
        self.assertEqual(len(shared), 2)
        runtime.reset_stats()
        runtime.update(definitions=second["definitions"])
        self.assertEqual(runtime.demand(second["root"]).value, exact(4))
        self.assertTrue(shared.isdisjoint(runtime.stats["by_node"]))

    def test_undeclared_read_rejected_in_dead_branch(self):
        with self.assertRaisesRegex(ValueError, "undeclared input: secret"):
            E.lower(program(["if", ["bool", True], ["lit", 1], ["read", "secret"]]), {}, "work")

    def test_malformed_grammar_and_output_contracts_refuse(self):
        invalid = [["var", "x"], ["at", "x", [["lit", 1]]], ["div", ["lit", 1], ["lit", 2]],
                   ["lit", True], ["lit", 1.5], ["add", ["lit", 1]], ["read", ""],
                   ["if", ["bool", 1], ["lit", 1], ["lit", 2]]]
        for expression in invalid:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                E.lower(program(expression), {"x": "x"}, "work")
        with self.assertRaisesRegex(ValueError, "declared outputs"):
            E.validated_program(program(["lit", 1]), [], ["other"])
        with self.assertRaises(ValueError):
            E.lower(dict(program(["lit", 1]), hidden=[]), {}, "work")

    def test_namespace_and_source_aliases_refuse_cycles(self):
        with self.assertRaisesRegex(ValueError, "aliases"):
            E.lower(program(["read", "x"]), {"x": "work/root"}, "work")
        with self.assertRaises(ValueError):
            E.lower(program(["lit", 1]), {}, "")
        cyclic = ["neg"]
        cyclic.append(cyclic)
        with self.assertRaisesRegex(ValueError, "cyclic"):
            E.lower(program(cyclic), {}, "work")

    def test_fingerprint_collision_never_conflates_distinct_definitions(self):
        with patch.object(E, "_fingerprint", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "collision"):
                E.lower(program(["add", ["lit", 1], ["lit", 2]]), {}, "work")

    def test_limits_refuse_depth_size_and_numeric_explosion(self):
        nested = ["lit", 1]
        for _ in range(E.MAX_DEPTH + 1):
            nested = ["neg", nested]
        with self.assertRaisesRegex(ValueError, "depth"):
            E.lower(program(nested), {}, "work")
        with self.assertRaisesRegex(ValueError, "operand"):
            E.lower(program(["add", *[["lit", 1]] * (E.MAX_OPERANDS + 1)]), {}, "work")
        with self.assertRaisesRegex(ValueError, "bit limit"):
            E.lower(program(["lit", 1 << E.MAX_INTEGER_BITS]), {}, "work")
        runtime, lowered, _ = fixture(program(["mul", ["read", "x"], ["read", "x"]]),
                                      {"x": 1 << (E.MAX_INTEGER_BITS - 1)})
        with self.assertRaisesRegex(ValueError, "bit limit"):
            runtime.demand(lowered["root"])

    def test_full_implementation_identity_is_bound_and_defensive(self):
        source = program(["add", ["lit", 2], ["lit", 3]])
        runtime, lowered, _ = fixture(source)
        source["metrics"]["answer"][1][1] = 99
        lowered["implementation"]["interpreter_sha256"] = "forged"
        self.assertEqual(runtime.demand(lowered["root"]).value, exact(5))
        for definition in lowered["definitions"].values():
            self.assertEqual(definition.params["implementation"], E.IMPLEMENTATION)
            self.assertEqual(definition.version, E.VERSION)
        forged = deepcopy(runtime.export())
        forged["definitions"][lowered["root"]]["params"]["implementation"]["compiler_sha256"] = "old"
        restored = R.Runtime.restore(forged, E.install(R.Registry()))
        with self.assertRaisesRegex(ValueError, "implementation"):
            restored.demand(lowered["root"])


if __name__ == "__main__":
    unittest.main()
