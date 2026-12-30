"""Replay actual observations, checked policies and held-out name decisions offline."""

import json
import unittest
from collections import Counter

import compile_behavior as compiler
from behavior_policy import Table, identify, masses, solve
from behavior_runtime import request, unique
from behavior_tasks import tasks
from check_behavior import check_plan, lower_bound
from method_sites import NAMES, OUT, feasible, sites
from report_methods import order, ranking, render


class Behavior(unittest.TestCase):
    def test_all_answers_all_cost_frontiers(self):
        records = {}
        for t in tasks():
            data = compiler.compile_task(t)
            self.assertEqual(data, json.loads((OUT / f"{t.name}-policy.json").read_text()))
            records[t.name] = data
        self.assertEqual([r["height"] for r in records.values()], [2, 2, 2, 5, 4, 9])
        self.assertEqual(sum(r["classes"] for r in records.values()), 120)
        self.assertEqual(compiler.render(records), (OUT / "POLICIES.md").read_text())

    def test_queries(self):
        for task in tasks():
            rows = tuple(task.outcomes())
            for expected in rows:
                answers = []
                while True:
                    reply = request(task, answers)
                    if reply["status"] == "identified":
                        self.assertEqual(
                            reply["aliases"],
                            [s for s, row in zip(task.choices, rows) if row == expected],
                        )
                        break
                    self.assertEqual(reply["status"], "query")
                    cell = expected[reply["question"]]
                    answers.append(
                        {"error": cell[6:]} if cell.startswith("error/") else json.loads(cell)[1]
                    )
                    self.assertLessEqual(len(answers), len(rows))
        t = tasks()[0]
        self.assertEqual(request(t, [], budget=0)["status"], "incomplete")
        self.assertEqual(request(t, [True])["status"], "inconsistent")
        self.assertEqual(request(t, [[-1, 0], [-1]])["aliases"], ["add(item)", "update([item])"])
        with self.assertRaises(ValueError):
            request(t, [[-1, 0], [-1], []])
        with self.assertRaises(ValueError):
            request(t, [], budget=-1)

    def test_aliases_and_bad_inputs(self):
        table = Table([["a"], ["a"]])
        height, [(score, plan)], _ = solve(table, [[1, 2]])
        self.assertEqual((height, score), (0, 0))
        self.assertEqual(identify(table, plan, [1, 2], self.fail, 0), ("identified", 1, []))
        with self.assertRaises(ValueError):
            solve(table, [[0, 1]])
        with self.assertRaises(ValueError):
            Table([("a",), ("a", "b")])
        with self.assertRaises(ValueError):
            masses([float("nan")])

    def test_false_certificates(self):
        rows = (("x", "z"), ("y", "x"), ("y", "y"))
        w = (1, 1, 1)
        self.assertEqual(lower_bound(rows, [w], 1), (3,))
        with self.assertRaisesRegex(ValueError, "shallower"):
            lower_bound(rows, [w], 2)
        with self.assertRaisesRegex(ValueError, "no such"):
            lower_bound(rows, [w], 0)
        for tree in (
            {"program": 0},
            {"ask": 1, "then": {}},
            {"ask": 1, "then": {x: {"program": 0} for x in "xyz"}},
            {
                "ask": 0,
                "then": {
                    "x": {"program": 0},
                    "y": {"ask": 1, "then": {"x": {"program": 1}, "y": {"program": 2}}},
                },
            },
        ):
            with self.assertRaises(ValueError):
                check_plan(rows, w, 2, 3, tree)

    def test_bindings_and_regression(self):
        sums = {
            k: v
            for v, k in (
                s.split()
                for s in (OUT.parent / "transport" / "SHA256SUMS").read_text().splitlines()
            )
        }
        pins = json.loads(
            (OUT.parent / "pretrained-adaptation/PORTFOLIO_MANIFEST.json").read_text()
        )
        for name in compiler.MODELS:
            data = json.loads((OUT / f"{name}.json").read_text())
            methods = json.loads((OUT / f"{name}-methods.json").read_text())
            self.assertEqual(data["adapter"], sums[name + ".safetensors"])
            for report in (data, methods):
                self.assertEqual(
                    report["revision"], pins["development"][data["model"]]["identity"]["revision"]
                )
                self.assertEqual(report["model"], data["model"])
        results = unique()
        self.assertEqual(results, json.loads((OUT / "unique.json").read_text()))
        self.assertEqual(len(results), 15)
        self.assertTrue(all(row["sequences"] == 364 for row in results.values()))

    def test_method_sources_and_ranking(self):
        rows, _ = ranking()
        self.assertEqual(Counter(r["package"] for r in rows), {"sympy": 32, "networkx": 32})
        for r in rows:
            self.assertIn(r["label"], feasible(r["kind"], r["arity"], r["used"]))
        self.assertEqual(render(), (OUT / "METHODS.md").read_text())
        prefix = "def f(x):\n    seen = set()\n    seen."
        ((record, visible),) = sites(prefix + "add(x)\n")
        self.assertEqual(visible, prefix)
        self.assertEqual(record["kind"], "set")
        self.assertEqual(list(sites(prefix + "add(x)\n    seen = []\n")), [])
        self.assertNotIn("clear", feasible("list", 0, True))
        with self.assertRaises(ValueError):
            order([float("inf")] * len(NAMES), {}, "set", 1, False, "raw")


if __name__ == "__main__":
    unittest.main()
