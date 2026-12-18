"""Independent result, incremental reuse, and refusal tests for the typed source face."""
import json
from pathlib import Path
import random
import tempfile
import unittest

import executable_sql as Q
import executable_work as W
import incremental_runtime as R
from incremental_journal import Journal
from test_executable_relations import bag, runtime
from test_executable_work import Provider


SCHEMAS = {"orders": {"id": "integer", "qty": "integer"},
           "prices": {"id": "integer", "unit": "integer"}}
SQL = "SELECT o.id, o.qty * p.unit AS total FROM orders AS o JOIN prices AS p ON o.id = p.id WHERE o.qty > 1"
CONTRACT = {"inputs": {"orders": "orders", "prices": "prices"}, "outputs": ["result"], "relations_schema": SCHEMAS}


def expected(orders, prices):
    return bag([{"id": o["id"], "total": o["qty"] * p["unit"]}
                for o in orders for p in prices if o["id"] == p["id"] and o["qty"] > 1])


def plan(sql=SQL):
    return Q.compile_queries({"result": sql}, SCHEMAS, ["result"])


class TypedSource(unittest.TestCase):
    def test_lowering_and_random_incremental_updates(self):
        rng = random.Random(1449)
        rt, lowered = runtime(plan(), {"orders": [], "prices": []})
        for _ in range(80):
            orders = [{"id": rng.randrange(4), "qty": rng.randrange(5)} for _ in range(rng.randrange(9))]
            prices = [{"id": rng.randrange(4), "unit": rng.randrange(8)} for _ in range(rng.randrange(9))]
            rt.update({"source/orders": bag(orders), "source/prices": bag(prices)})
            got = rt.demand(lowered["root"])
            self.assertEqual(got.value["metrics"]["result"], expected(orders, prices))
            self.assertEqual(got.to_record(), rt.cold(lowered["root"]).to_record())

    def test_union_distinct_topk_and_precedence(self):
        query = ("SELECT DISTINCT id, qty + 2 * 3 AS total FROM orders WHERE NOT qty = 0 "
                 "ORDER BY total DESC LIMIT 1 UNION ALL SELECT id, unit AS total FROM prices")
        values = {"orders": bag([{"id": 1, "qty": 2}, {"id": 1, "qty": 2}, {"id": 2, "qty": 1}]),
                  "prices": bag([{"id": 7, "unit": 3}, {"id": 7, "unit": 3}])}
        rt, lowered = runtime(plan(query), values)
        self.assertEqual(rt.demand(lowered["root"]).value["metrics"]["result"],
                         bag([{"id": 1, "total": 8}, {"id": 7, "total": 3}, {"id": 7, "total": 3}]))

    def test_exact_negative_controls(self):
        for sql in (
            "SELECT id FROM orders JOIN prices ON orders.id = prices.id",
            "SELECT nope FROM orders", "SELECT id FROM secrets",
            "SELECT id FROM orders WHERE qty + 1",
            "SELECT id FROM orders WHERE qty = '1'",
            "SELECT id FROM orders WHERE qty = TRUE",
            "SELECT id FROM orders WHERE qty < '1'",
            "SELECT id FROM orders; DROP TABLE orders",
            "SELECT * FROM orders", "SELECT id FROM orders LIMIT 1",
            "SELECT id FROM orders ORDER BY id",
            "SELECT id FROM orders UNION ALL SELECT unit AS other FROM prices",
            "SELECT id, qty AS id FROM orders",
            "SELECT o.id FROM orders AS o JOIN prices AS o ON o.id = o.id",
            "SELECT o.id FROM orders AS o JOIN prices AS p ON o.id = o.qty",
            "SELECT id FROM orders -- comment",
            "SELECT id FROM orders WHERE " + "(" * 40 + "TRUE" + ")" * 40,
        ):
            with self.subTest(sql=sql), self.assertRaises(ValueError):
                plan(sql)

    def test_explicit_contract_opt_in_and_legacy_isolation(self):
        raw = json.dumps({"sql": {"result": SQL}})
        self.assertEqual(W.parse_program(raw, CONTRACT, "relations"), plan())
        with self.assertRaises(ValueError):
            W.parse_program(raw, {"inputs": CONTRACT["inputs"], "outputs": ["result"]}, "relations")
        for text in (json.dumps({"sql": {"extra": SQL}}), json.dumps({"sql": {"result": SQL}, "extra": 1})):
            with self.assertRaises(ValueError):
                W.parse_program(text, CONTRACT, "relations")
        with self.assertRaises(ValueError):
            W.parse_program(json.dumps(plan()), CONTRACT, "relations")

    def test_actual_work_reuses_and_guards_schema_on_new_world(self):
        def checker(reader, inputs, metrics, parameters):
            def expand(entries):
                return [entry["row"] for entry in entries for _ in range(entry["weight"])]
            want = expected(expand(reader.get(inputs["orders"])), expand(reader.get(inputs["prices"])))
            return {"accepted": metrics == {"result": want}, "reason": "independent loops"}
        reg = W.install(R.Registry())
        W.register_checker(reg, "sql-check", "1", checker)
        with tempfile.TemporaryDirectory() as tmp:
            j = Journal(Path(tmp) / "work.sqlite", reg)
            prices = [{"id": 1, "unit": 4}]
            j.create("live", "genesis", R.Runtime({"orders": bag([{"id": 1, "qty": 2}]),
                     "prices": bag(prices), "permit": True}, {}, reg, scope="sql-test"))
            work = W.Work(j, "live")
            work.bridge.actuator.configure("resources", {"tokens": 1000})
            work.configure("configure", "query", {**CONTRACT, "intent": "order totals",
                "checker": {"op": "sql-check", "version": "1", "params": {}}, "guards": ["permit"]},
                program_kind="relations")
            provider = Provider({"sql": {"result": SQL}})
            self.assertEqual(work.answer("query", provider).value["status"], "ready")
            self.assertEqual(provider.requests[0]["grammar"]["frontend"], Q.FRONTEND)
            self.assertEqual(provider.requests[0]["grammar"]["schemas"], SCHEMAS)
            for n in range(3, 13):
                orders = [{"id": 1, "qty": n}] * 2
                j.commit("live", "change-" + str(n), expected_head=j.head("live").event_id,
                         updates={"orders": bag(orders)})
                self.assertEqual(work.answer("query", provider).value["answer"], {"result": expected(orders, prices)})
            self.assertEqual(provider.calls, 1)
            j.commit("live", "invalid", expected_head=j.head("live").event_id,
                     updates={"orders": bag([{"id": 1, "qty": True}])})
            self.assertEqual(work.current("query").value["status"], "unknown")
            self.assertEqual(work.answer("query", provider).value["status"], "unknown")
            self.assertEqual(provider.calls, 1)
            j.commit("live", "restored", expected_head=j.head("live").event_id,
                     updates={"orders": bag([{"id": 1, "qty": 3}])})
            self.assertEqual(work.answer("query", provider).value["status"], "ready")
            self.assertEqual(provider.calls, 1)


if __name__ == "__main__":
    unittest.main()
