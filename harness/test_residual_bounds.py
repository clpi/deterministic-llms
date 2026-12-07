"""Finite exhaustive checks against an independent concrete AST interpreter."""
from fractions import Fraction
import itertools
import unittest

import residual_bounds as B
from incremental_runtime import Definition, Registry, Runtime


def q(value):
    return Fraction(value) if type(value) is int else Fraction(*value)


def number(node, factors, assignment, sources):
    """Concrete semantics: no interval or production evaluator is called."""
    op = node[0]
    if op == "lit":
        return q(node[1])
    if op == "var":
        return q(factors[node[1]][assignment[node[1]]])
    if op == "read":
        return q(sources[node[1]])
    if op == "at":
        return number(node[2][assignment[node[1]]], factors, assignment, sources)
    if op == "if":
        return number(node[2] if predicate(node[1], factors, assignment, sources) else node[3],
                      factors, assignment, sources)
    args = [number(child, factors, assignment, sources) for child in node[1:]]
    if op == "add":
        return sum(args, Fraction(0))
    if op == "sub":
        return args[0] - args[1]
    if op == "neg":
        return -args[0]
    if op == "mul":
        value = Fraction(1)
        for arg in args:
            value *= arg
        return value
    if op == "min":
        return min(args)
    if op == "max":
        return max(args)
    raise AssertionError(op)


def predicate(node, factors, assignment, sources):
    op = node[0]
    if op == "bool":
        return node[1]
    if op == "and":
        return all(predicate(child, factors, assignment, sources) for child in node[1:])
    if op == "or":
        return any(predicate(child, factors, assignment, sources) for child in node[1:])
    if op == "not":
        return not predicate(node[1], factors, assignment, sources)
    left, right = (number(child, factors, assignment, sources) for child in node[1:])
    return {"le": left <= right, "lt": left < right, "eq": left == right}[op]


def boxes(factors):
    names = sorted(factors)
    choices = [[(lo, hi) for lo in range(len(factors[name]))
                for hi in range(lo + 1, len(factors[name]) + 1)] for name in names]
    for intervals in itertools.product(*choices):
        yield {name: list(interval) for name, interval in zip(names, intervals)}


def assignments(box):
    names = sorted(box)
    for indices in itertools.product(*(range(*box[name]) for name in names)):
        yield dict(zip(names, indices))


class BoundsTests(unittest.TestCase):
    def assert_encloses(self, interval, value):
        if interval is not None:
            self.assertLessEqual(q(interval["lower"]), value)
            self.assertGreaterEqual(q(interval["upper"]), value)

    def test_exhaustive_small_numeric_programs_and_boxes(self):
        factors = {"x": [-3, 0, 2], "y": [[-1, 2], 4]}
        atoms = [["var", "x"], ["var", "y"], ["lit", -2], ["lit", [2, 3]]]
        expressions = list(atoms)
        for op in ("add", "sub", "mul", "min", "max"):
            expressions += [[op, left, right] for left, right in itertools.product(atoms, repeat=2)]
        expressions += [["neg", atom] for atom in atoms]
        tests = [[op, ["var", "x"], ["var", "y"]] for op in ("le", "lt", "eq")]
        expressions += [["if", condition, left, right]
                        for condition in tests for left, right in itertools.product(atoms, repeat=2)]
        expressions += [
            ["mul", ["sub", ["var", "x"], ["var", "y"]],
             ["add", ["var", "x"], ["var", "y"]], ["lit", [-3, 7]]],
            ["min", ["var", "x"], ["var", "y"], ["lit", 0]],
            ["max", ["var", "x"], ["var", "y"], ["lit", 0]],
            ["at", "x", [["mul", ["var", "y"], ["lit", -1]], ["lit", 7], ["neg", ["var", "y"]]]],
        ]
        program = {"metrics": {"m" + str(i): expr for i, expr in enumerate(expressions)}, "constraints": []}
        for box in boxes(factors):
            result = B.bound_program(program, factors, box, {}.__getitem__)
            self.assertIs(result["feasible"], True)
            for assignment in assignments(box):
                for name, expression in program["metrics"].items():
                    self.assert_encloses(result["metrics"][name], number(expression, factors, assignment, {}))
            if all(hi == lo + 1 for lo, hi in box.values()):
                point = B.point_outcome(program, factors, box, {}.__getitem__)
                self.assertEqual(point["status"], "eligible")
                assignment = next(assignments(box))
                self.assertEqual({k: q(v) for k, v in point["metrics"].items()},
                                 {k: number(v, factors, assignment, {}) for k, v in program["metrics"].items()})

    def test_exhaustive_three_valued_constraints(self):
        factors = {"x": [-2, 0, 3], "y": [-1, 2]}
        comparisons = [[op, ["var", "x"], ["var", "y"]] for op in ("le", "lt", "eq")]
        tests = comparisons + [["not", p] for p in comparisons]
        tests += [[op, left, right] for op in ("and", "or")
                  for left, right in itertools.product(comparisons, repeat=2)]
        tests += [["and", ["bool", True], ["not", ["lt", ["var", "x"], ["lit", -2]]]],
                  ["or", ["bool", False], ["eq", ["var", "x"], ["lit", 0]]]]
        for condition in tests:
            program = {"metrics": {"v": ["var", "x"]}, "constraints": [condition]}
            for box in boxes(factors):
                actual = B.bound_program(program, factors, box, {}.__getitem__)["feasible"]
                concrete = [predicate(condition, factors, point, {}) for point in assignments(box)]
                if actual is True:
                    self.assertTrue(all(concrete))
                elif actual is False:
                    self.assertFalse(any(concrete))
                if all(hi == lo + 1 for lo, hi in box.values()):
                    self.assertIs(actual, concrete[0])

    def test_signed_rationals_are_exact(self):
        program = {"metrics": {"v": ["mul", ["read", "rate"], ["var", "x"], ["lit", [-5, 7]]]},
                   "constraints": []}
        result = B.bound_program(program, {"x": [[-3, 2], [5, 3]]}, {"x": [0, 2]},
                                 {"rate": {"range": [[-2, 3], [4, 5]]}}.__getitem__)
        self.assertEqual(result["metrics"]["v"], {"lower": [-20, 21], "upper": [6, 7]})

    def test_repeated_variable_overapproximation_is_not_an_exact_point(self):
        program = {"metrics": {"difference": ["sub", ["var", "x"], ["var", "x"]],
                               "square": ["mul", ["var", "x"], ["var", "x"]]}, "constraints": []}
        result = B.bound_program(program, {"x": [-3, 2]}, {"x": [0, 2]}, {}.__getitem__)
        self.assertEqual(result["metrics"]["difference"], {"lower": -5, "upper": 5})
        self.assertEqual(result["metrics"]["square"], {"lower": -6, "upper": 9})
        for i, value in enumerate((-3, 2)):
            self.assertEqual(B.point_outcome(program, {"x": [-3, 2]}, {"x": [i, i + 1]}, {}.__getitem__),
                             {"status": "eligible", "metrics": {"difference": 0, "square": value * value}, "reasons": []})

    def test_at_refines_factor_and_accepts_arbitrary_json_options(self):
        p = {"metrics": {"v": ["at", "x", [["sub", ["var", "x"], ["lit", -3]],
                                              ["sub", ["var", "x"], ["lit", 2]]]]}, "constraints": []}
        self.assertEqual(B.bound_program(p, {"x": [-3, 2]}, {"x": [0, 2]}, {}.__getitem__)["metrics"]["v"],
                         {"lower": 0, "upper": 0})
        factors = {"choice": [{"layout": ["a"]}, True, [1, 2]]}
        p = {"metrics": {"v": ["at", "choice", [["lit", 8], ["lit", -4], ["lit", [1, 3]]]]}, "constraints": []}
        self.assertEqual(B.point_outcome(p, factors, {"choice": [2, 3]}, {}.__getitem__)["metrics"], {"v": [1, 3]})
        with self.assertRaises(ValueError):
            B.validate_program({"metrics": {"v": ["var", "choice"]}, "constraints": []}, factors)

    def test_missing_and_null_sources_remain_unknown(self):
        p = {"metrics": {"known": ["lit", 3], "missing": ["read", "absent"]},
             "constraints": [["le", ["read", "permission"], ["lit", 1]]]}
        result = B.bound_program(p, {}, {}, {}.__getitem__)
        self.assertIsNone(result["feasible"])
        self.assertIsNone(result["metrics"]["missing"])
        self.assertEqual(B.point_outcome(p, {}, {}, {}.__getitem__)["status"], "unknown")
        self.assertEqual(B.point_outcome(p, {}, {}, {"absent": None, "permission": None}.__getitem__)["status"], "unknown")
        self.assertEqual(B.point_outcome(p, {}, {}, {"absent": 7, "permission": 0}.__getitem__),
                         {"status": "eligible", "metrics": {"known": 3, "missing": 7}, "reasons": []})

    def test_uncertain_condition_takes_hull_and_uncertain_source_is_not_exact(self):
        p = {"metrics": {"v": ["if", ["le", ["read", "gate"], ["lit", 0]],
                                     ["read", "left"], ["read", "right"]]}, "constraints": []}
        sources = {"gate": {"range": [-1, 1]}, "left": {"range": [2, 3]}, "right": {"range": [5, 7]}}
        self.assertEqual(B.bound_program(p, {}, {}, sources.__getitem__)["metrics"]["v"], {"lower": 2, "upper": 7})
        self.assertEqual(B.point_outcome(p, {}, {}, sources.__getitem__)["status"], "unknown")
        for gate, left, right in itertools.product((-1, 0, 1), (2, 3), (5, 6, 7)):
            value = number(p["metrics"]["v"], {}, {}, {"gate": gate, "left": left, "right": right})
            self.assert_encloses(B.bound_program(p, {}, {}, sources.__getitem__)["metrics"]["v"], value)

    def test_short_circuit_and_read_sharing(self):
        reads = []
        def read(key):
            reads.append(key)
            self.assertEqual(key, "used")
            return 4
        p = {"metrics": {"v": ["if", ["or", ["bool", True], ["le", ["read", "unused"], ["lit", 0]]],
                                      ["add", ["read", "used"], ["read", "used"]], ["read", "unused"]]},
             "constraints": []}
        self.assertEqual(B.point_outcome(p, {}, {}, read)["metrics"], {"v": 8})
        self.assertEqual(reads, ["used"])
        p["constraints"] = [["and", ["bool", False], ["le", ["read", "unused"], ["lit", 0]]]]
        self.assertEqual(B.point_outcome(p, {}, {}, read)["status"], "ineligible")
        self.assertEqual(reads, ["used"])
        p["constraints"] = [["bool", None], ["bool", False]]
        self.assertIs(B.bound_program(p, {}, {}, read)["feasible"], False)

    def test_malformed_reads_raise(self):
        p = {"metrics": {"v": ["read", "source"]}, "constraints": []}
        bad = [True, "1", 1.0, float("nan"), (1, 2), [1, 0], [1, -2],
               {"range": [2, 1]}, {"range": [0]}, {"range": [0, 1], "extra": True},
               {"range": [False, 1]}, {"range": [0, None]}, {"lower": 0, "upper": 1}]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                B.bound_program(p, {}, {}, {"source": value}.__getitem__)
        def failed(key):
            raise RuntimeError("reader failed")
        with self.assertRaisesRegex(RuntimeError, "reader failed"):
            B.bound_program(p, {}, {}, failed)

    def test_invalid_ast_rejected_including_unreachable_branch(self):
        bad = [["lit", True], ["lit", 1.0], ["lit", [1, 0]], ["lit", 1, 2],
               ["var", "absent"], ["read", ""], ["read", "x", "default"],
               ["add"], ["mul", ["lit", 1]], ["sub", ["lit", 1]],
               ["neg", ["lit", 1], ["lit", 2]], ["pow", ["lit", 2], ["lit", 3]],
               ["at", "x", [["lit", 1]]], ["at", "absent", []],
               ["if", ["bool", 1], ["lit", 1], ["lit", 2]],
               ["if", ["bool", True], ["lit", 1], ["lit", False]],
               ["if", ["and", ["bool", True]], ["lit", 1], ["lit", 2]],
               ("lit", 1)]
        for expression in bad:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                B.validate_program({"metrics": {"v": expression}, "constraints": []}, {"x": [0, 1]})
        for p in ({"metrics": {}, "constraints": []}, {"metrics": {"v": ["lit", 1]}},
                  {"metrics": {"v": ["lit", 1]}, "constraints": [], "extra": 0},
                  {"metrics": {"v": ["lit", 1]}, "constraints": [["le", ["lit", 1]]]}):
            with self.assertRaises(ValueError):
                B.validate_program(p, {})

    def test_invalid_domains_boxes_and_point_box(self):
        p = {"metrics": {"v": ["lit", 1]}, "constraints": []}
        for factors in ({"x": []}, {"x": (0, 1)}, {"": [0]}, {1: [0]}, []):
            with self.assertRaises(ValueError):
                B.validate_program(p, factors)
        for box in ({}, {"x": [0, 1], "extra": [0, 1]}, {"x": [False, 1]},
                    {"x": [0, 0]}, {"x": [-1, 1]}, {"x": [0, 3]}, {"x": [1, 0]}, {"x": [0.0, 1]}):
            with self.assertRaises(ValueError):
                B.bound_program(p, {"x": [0, 1]}, box, {}.__getitem__)
        with self.assertRaises(ValueError):
            B.point_outcome(p, {"x": [0, 1]}, {"x": [0, 2]}, {}.__getitem__)

    def test_validation_returns_defensive_copy(self):
        p = {"metrics": {"v": ["lit", [2, 3]]}, "constraints": []}
        checked = B.validate_program(p, {})
        checked["metrics"]["v"][1][0] = 9
        self.assertEqual(p["metrics"]["v"], ["lit", [2, 3]])

    def test_runtime_absence_and_requalification(self):
        program = {"metrics": {"cost": ["read", "cost"]},
                   "constraints": [["le", ["read", "gate"], ["lit", 0]]]}
        def evaluate(reader, params):
            def read(key):
                if not reader.exists(key):
                    raise KeyError(key)
                return reader.get(key)
            return B.point_outcome(program, {}, {}, read)
        registry = Registry().register("interval-test", "1", evaluate)
        runtime = Runtime({}, {}, registry)
        runtime.update(definitions={"result": Definition("interval-test", "1")})
        self.assertEqual(runtime.demand("result").value["status"], "unknown")
        runtime.update({"gate": 0, "cost": 4})
        self.assertEqual(runtime.demand("result").value, {"status": "eligible", "metrics": {"cost": 4}, "reasons": []})
        runtime.update({"cost": {"range": [4, 6]}})
        self.assertEqual(runtime.demand("result").value["status"], "unknown")
        runtime.update({"gate": 1})
        receipt = runtime.demand("result")
        self.assertEqual(receipt.value["status"], "ineligible")
        self.assertFalse(any(d.key == "cost" for d in receipt.dependencies))
        runtime.update(remove=("gate",))
        self.assertEqual(runtime.demand("result").value["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
