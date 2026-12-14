"""Frozen relational work population, independent oracles and real-provider driver.

The benchmark supplies no neural outputs. Providers are injected and every call,
failure, charge and raw observation is retained. Reference plans are used only
for qualification and the explicitly named handwritten control. They are never
passed to a provider request. Contract variants are the independent statistical
units; the eight states within a contract are correlated longitudinal updates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import random
import statistics
import tempfile
from time import perf_counter

import executable_sql as SQL
import executable_work as W
from incremental_journal import Journal
import incremental_runtime as R


SCHEMA = "prlm.executable-relations-benchmark.v1"
CHECKER = "benchmark.relations.independent"
CHECKER_VERSION = "1"
FAMILIES = ("orders", "access", "events", "reconciliation", "ranking", "eligibility")
METHODS = ("direct_cache", "synthesize_once", "current_only_repair", "retained_repair")
STATES = 8
DEFAULT_FRONTEND = W.DEFAULT_FRONTEND
FRONTENDS = W.FRONTENDS


def cells(methods=METHODS, frontends=(DEFAULT_FRONTEND,)):
    """Ordered (method, frontend) cells; the default is one cell per method."""
    return tuple((method, frontend) for frontend in frontends for method in methods)


def cell_label(method, frontend):
    return method if frontend == DEFAULT_FRONTEND else method + "@" + frontend


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def encode_rows(rows):
    """Independent positive-bag encoding; does not call the relation engine."""
    counts = Counter(canonical(row) for row in rows)
    return [{"row": json.loads(key), "weight": counts[key]} for key in sorted(counts)]


def expand(value):
    if type(value) is not list:
        raise ValueError("bag must be a list")
    result = []
    for entry in value:
        if (type(entry) is not dict or set(entry) != {"row", "weight"}
                or type(entry["row"]) is not dict or type(entry["weight"]) is not int
                or not 0 < entry["weight"] <= 10000):
            raise ValueError("invalid positive-bag entry")
        result.extend(deepcopy(entry["row"]) for _ in range(entry["weight"]))
        if len(result) > 10000:
            raise ValueError("benchmark bag exceeds expansion envelope")
    return result


def normalize_answer(value):
    """Bag order is immaterial; exact row values and multiplicities are not."""
    if type(value) is not dict or set(value) != {"result"}:
        raise ValueError("answer requires exactly the result field")
    return {"result": encode_rows(expand(value["result"]))}


def _spec(family, variant, revision=0):
    if family not in FAMILIES or type(variant) is not int or not 0 <= variant <= 3:
        raise ValueError("unknown family or variant")
    if revision not in (0, 1):
        raise ValueError("revision must be zero or one")
    params = {"family": family, "variant": variant, "revision": revision}
    if family == "orders":
        params.update(threshold=12 + 11 * variant, comparison="lt" if revision else "ge")
    elif family == "access":
        params.update(minimum=variant + 2 + 3 * revision)
    elif family == "events":
        params.update(kind="refund" if revision else "sale", minimum=variant)
    elif family == "reconciliation":
        params.update(match_amount=not bool(revision))
    elif family == "ranking":
        params.update(cap=6 + variant, limit=(1, 2, 3, 2)[variant],
                      direction="asc" if revision else "desc")
    else:
        params.update(minimum=variant + 1 + 5 * revision)
    return params


def oracle(parameters, values):
    """Imperative relational reference with no proposal/interpreter dependency."""
    p = parameters
    rows = {name: expand(value) for name, value in values.items()}
    family = p["family"]
    result = []
    if family == "orders":
        groups = {}
        for order in rows["orders"]:
            for price in rows["prices"]:
                if order["sku"] != price["sku"]:
                    continue
                amount = order["qty"] * price["unit"]
                selected = amount >= p["threshold"] if p["comparison"] == "ge" else amount < p["threshold"]
                if not selected:
                    continue
                group = groups.setdefault(order["region"], [0, 0])
                group[0] += 1
                group[1] += amount
        result = [{"group": {"region": region}, "count": count,
                   "sums": {"revenue": revenue}}
                  for region, (count, revenue) in groups.items()]
    elif family == "access":
        grants = {(row["user"], row["resource"]) for row in rows["grants"]}
        revoked = {row["user"] for row in rows["revoked"]}
        result = [row for row in rows["requests"] if row["level"] >= p["minimum"]
                  and (row["user"], row["resource"]) not in grants
                  and row["user"] not in revoked]
    elif family == "events":
        unique = {(row["event"], row["team"], row["value"])
                  for row in rows["events"] if row["kind"] == p["kind"]
                  and row["value"] >= p["minimum"]}
        groups = {}
        for _, team, value in unique:
            group = groups.setdefault(team, [0, 0])
            group[0] += 1
            group[1] += value
        result = [{"group": {"team": team}, "count": count, "sums": {"value": total}}
                  for team, (count, total) in groups.items()]
    elif family == "reconciliation":
        def key(row):
            return (row["key"], row["amount"]) if p["match_amount"] else (row["key"],)
        actual_keys, expected_keys = ({key(row) for row in rows[name]}
                                     for name in ("actual", "expected"))
        result = [{**row, "side": "actual"} for row in rows["actual"] if key(row) not in expected_keys]
        result += [{**row, "side": "expected"} for row in rows["expected"] if key(row) not in actual_keys]
    elif family == "ranking":
        eligible = [row for row in rows["candidates"] if row["cost"] <= p["cap"]]
        sign = -1 if p["direction"] == "desc" else 1
        eligible.sort(key=lambda row: (sign * row["score"], row["cost"], row["id"], canonical(row)))
        result = eligible[:p["limit"]]
    elif family == "eligibility":
        pairs = set()
        for employee in rows["employees"]:
            for team in rows["teams"]:
                if employee["team"] != team["team"]:
                    continue
                for project in rows["projects"]:
                    if (team["project"] == project["project"] and project["active"] is True
                            and employee["clearance"] >= project["required"]
                            and employee["clearance"] >= p["minimum"]):
                        pairs.add((employee["id"], project["project"]))
        result = [{"employee": employee, "project": project} for employee, project in pairs]
    else:
        raise ValueError("unknown relation family")
    return {"result": encode_rows(result)}


def _raw_states(family, variant):
    """Eight frozen states: initial, six data changes, one semantic revision."""
    v = variant
    snapshots = []
    def save(label, values):
        snapshots.append({"label": label, "revision": 0,
                          "values": {name: encode_rows(rows) for name, rows in values.items()}})
    if family == "orders":
        values = {"orders": [{"order": "o1", "sku": "A", "qty": 2, "region": "north"},
                              {"order": "o2", "sku": "B", "qty": 3, "region": "south"},
                              {"order": "o3", "sku": "A", "qty": 1, "region": "north"}],
                  "prices": [{"sku": "A", "unit": 7 + v}, {"sku": "B", "unit": 13 + v}]}
        save("initial", values)
        values["orders"].append({"order": "o4", "sku": "X", "qty": 4, "region": "new"})
        save("unseen_unmatched_key", values)
        values["prices"].append({"sku": "X", "unit": 17 + v})
        values["orders"].append(deepcopy(values["orders"][1]))
        save("new_join_match_and_duplicate", values)
        values["prices"] = [row for row in values["prices"] if row["sku"] != "A"]
        save("delete_join_support", values)
        values["prices"][0]["sku"] = "X"
        save("change_join_key", values)
        values["prices"].append({"sku": "B", "unit": 19 + v})
        values["orders"].append({"order": "o5", "sku": "B", "qty": 5, "region": "new"})
        save("simultaneous_join_insertions", values)
        values = {"orders": [{"order": "z1", "sku": "Z", "qty": 9, "region": "fresh"},
                              {"order": "z2", "sku": "Z", "qty": 11, "region": "fresh"}],
                  "prices": [{"sku": "Z", "unit": 31 + v}, {"sku": "Z", "unit": 37 + v}]}
        save("replace_all_inputs", values)
    elif family == "access":
        minimum = _spec(family, v)["minimum"]
        values = {"requests": [{"user": "a", "resource": "r1", "level": minimum},
                                {"user": "b", "resource": "r2", "level": minimum + 1},
                                {"user": "c", "resource": "r1", "level": minimum + 2}],
                  "grants": [{"user": "a", "resource": "r1"}], "revoked": [{"user": "c"}]}
        save("initial", values)
        values["requests"].append({"user": "d", "resource": "r3", "level": minimum + 1})
        save("unseen_request_key", values)
        values["requests"].append(deepcopy(values["requests"][1]))
        save("duplicate_pending_request", values)
        values["grants"] = []
        save("delete_last_grant_support", values)
        values["grants"] = [{"user": "d", "resource": "r3"}]
        save("new_anti_join_match", values)
        values["revoked"] = [{"user": "b"}]
        save("change_revocation_membership", values)
        values = {"requests": [{"user": "fresh", "resource": "r9", "level": minimum + 1},
                                {"user": "other", "resource": "r8", "level": minimum - 1}],
                  "grants": [], "revoked": []}
        save("replace_all_inputs", values)
    elif family == "events":
        values = {"events": [{"event": "e1", "team": "a", "value": 4 + v, "kind": "sale"},
                             {"event": "e2", "team": "a", "value": 6 + v, "kind": "refund"},
                             {"event": "e3", "team": "b", "value": 8 + v, "kind": "sale"}]}
        save("initial", values)
        values["events"].append({"event": "e4", "team": "new", "value": 11 + v, "kind": "sale"})
        save("unseen_group_key", values)
        values["events"].append(deepcopy(values["events"][2]))
        save("duplicate_event", values)
        values["events"] = [row for row in values["events"] if row["event"] != "e1"]
        save("delete_last_group_support", values)
        for row in values["events"]:
            if row["event"] == "e3":
                row["kind"] = "refund"
        save("change_filter_membership", values)
        values["events"].append({"event": "e2", "team": "a", "value": 17 + v, "kind": "sale"})
        save("same_event_new_tuple", values)
        values = {"events": [{"event": "z1", "team": "fresh", "value": 21 + v, "kind": "sale"},
                             {"event": "z2", "team": "fresh", "value": 13 + v, "kind": "refund"}]}
        save("replace_all_inputs", values)
    elif family == "reconciliation":
        values = {"actual": [{"key": "a", "amount": 3 + v}, {"key": "b", "amount": 7 + v}],
                  "expected": [{"key": "a", "amount": 3 + v}, {"key": "b", "amount": 8 + v},
                               {"key": "c", "amount": 10 + v}]}
        save("initial", values)
        values["actual"].append({"key": "d", "amount": 100 + v})
        save("unseen_discrepancy_key", values)
        values["actual"].append(deepcopy(values["actual"][1]))
        save("duplicate_unmatched_row", values)
        values["expected"] = [row for row in values["expected"] if row["key"] != "b"]
        save("delete_counterpart", values)
        values["expected"][0]["amount"] = 9 + v
        save("change_composite_join_match", values)
        values["actual"].append({"key": "c", "amount": 10 + v})
        values["expected"].append({"key": "d", "amount": 100 + v})
        save("simultaneous_counterpart_insertions", values)
        values = {"actual": [{"key": "z", "amount": 30 + v}, {"key": "y", "amount": 40 + v}],
                  "expected": [{"key": "z", "amount": 31 + v}, {"key": "x", "amount": 50 + v}]}
        save("replace_all_inputs", values)
    elif family == "ranking":
        cap = _spec(family, v)["cap"]
        values = {"candidates": [{"id": "a", "score": 20, "cost": v + 2, "group": "x"},
                                  {"id": "b", "score": 20, "cost": v + 1, "group": "y"},
                                  {"id": "c", "score": 30, "cost": cap + 1, "group": "x"},
                                  {"id": "d", "score": 10, "cost": 2, "group": "z"}]}
        save("initial", values)
        values["candidates"].append({"id": "e", "score": 100, "cost": cap, "group": "new"})
        save("unseen_top_candidate", values)
        values["candidates"].append(deepcopy(values["candidates"][-1]))
        save("duplicate_consumes_rank_slots", values)
        values["candidates"] = [row for row in values["candidates"] if row["id"] != "e"]
        save("delete_top_support", values)
        values["candidates"][2]["cost"] = cap
        save("change_filter_membership", values)
        values["candidates"][3].update(score=30, cost=cap)
        save("new_exact_order_tie", values)
        values = {"candidates": [{"id": "f", "score": 40, "cost": cap - 1, "group": "fresh"},
                                  {"id": "g", "score": 30, "cost": cap, "group": "fresh"},
                                  {"id": "h", "score": 50, "cost": 0, "group": "fresh"},
                                  {"id": "i", "score": 60, "cost": cap, "group": "fresh"}]}
        save("replace_all_inputs", values)
    else:
        minimum = _spec(family, v)["minimum"]
        values = {"employees": [{"id": "e1", "team": "t1", "clearance": minimum + 3},
                                 {"id": "e2", "team": "t2", "clearance": minimum + 1},
                                 {"id": "e3", "team": "t1", "clearance": minimum - 1}],
                  "teams": [{"team": "t1", "project": "p1"}, {"team": "t2", "project": "p2"}],
                  "projects": [{"project": "p1", "required": minimum + 1, "active": True},
                               {"project": "p2", "required": minimum + 2, "active": True}]}
        save("initial", values)
        values["employees"].append({"id": "e4", "team": "t3", "clearance": minimum + 10})
        save("unseen_unmatched_team", values)
        values["teams"].append(deepcopy(values["teams"][0]))
        save("duplicate_join_path", values)
        values["projects"] = [row for row in values["projects"] if row["project"] != "p1"]
        save("delete_second_join_support", values)
        values["teams"].append({"team": "t3", "project": "p2"})
        save("activate_previously_unmatched_path", values)
        values["projects"].append({"project": "p3", "required": minimum, "active": True})
        values["teams"].append({"team": "t1", "project": "p3"})
        save("simultaneous_multihop_insertions", values)
        values = {"employees": [{"id": "fresh1", "team": "fresh", "clearance": minimum + 1},
                                 {"id": "fresh2", "team": "fresh", "clearance": minimum + 2}],
                  "teams": [{"team": "fresh", "project": "new"}],
                  "projects": [{"project": "new", "required": minimum, "active": True}]}
        save("replace_all_inputs", values)
    save("semantic_revision", values)
    snapshots[-1]["revision"] = 1
    return snapshots


def _intent(p):
    family = p["family"]
    introduction = ("Maintain one named output result as a positive bag of JSON rows. "
                    "Each input is a bag encoded as [{row:object,weight:positive_integer},...]. "
                    "Multiplicity represents repeated identical rows. Output array order is immaterial; "
                    "exact row values and multiplicities determine the answer. ")
    if family == "orders":
        rule = ("orders rows have order, sku, qty, region; prices rows have sku, unit. "
                "Join every matching sku pair with bag multiplicities multiplied. "
                "Compute revenue=qty*unit for each pair, retain revenue "
                + (">=" if p["comparison"] == "ge" else "<") + " " + str(p["threshold"])
                + ", then group by region. Output rows exactly "
                "{group:{region:region},count:number_of_retained_pairs,sums:{revenue:total_revenue}}. "
                "Emit no empty groups; counts and sums include multiplicities.")
    elif family == "access":
        rule = ("requests rows have user,resource,level; grants have user,resource; revoked have user. "
                "Return original request rows whose level >= " + str(p["minimum"])
                + ", for which NO grant has the same user AND resource, and for which NO revoked "
                "row has the same user. Preserve multiplicity of qualifying requests. "
                "Grant or revoked multiplicity affects presence only.")
    elif family == "events":
        rule = ("events rows have event,team,value,kind. Keep kind equal to " + json.dumps(p["kind"])
                + " and value >= " + str(p["minimum"])
                + ". Project to event,team,value, remove duplicate triples regardless of original "
                "multiplicity, then group by team. Output rows exactly "
                "{group:{team:team},count:number_of_distinct_triples,sums:{value:sum_of_values}}. "
                "Different values for the same event ID are different triples; emit no empty groups.")
    elif family == "reconciliation":
        fields = "key AND amount" if p["match_amount"] else "key only, ignoring amount"
        rule = ("actual and expected rows have key,amount. This is presence-based reconciliation. "
                "A counterpart matches on " + fields + ". Return each actual row with no expected "
                "counterpart, adding side='actual'; also return each expected row with no actual "
                "counterpart, adding side='expected'. Union those bags. Preserve unmatched-row "
                "multiplicities; matched multiplicities need not be equal. Output fields key,amount,side.")
    elif family == "ranking":
        rule = ("candidates rows have id,score,cost,group. Keep cost <= " + str(p["cap"])
                + ". Order by score " + p["direction"] + ", then cost asc, then id asc, "
                "then canonical JSON row as the deterministic final tie. Select the first "
                + str(p["limit"]) + " occurrences, so duplicates consume slots. Return their original "
                "rows as a bag; output array order is immaterial. Fewer eligible occurrences returns all.")
    else:
        rule = ("employees rows have id,team,clearance; teams have team,project; projects have "
                "project,required,active. Join employees to teams on team, then to projects on project. "
                "Keep active=true, employee.clearance >= project.required, and employee.clearance >= "
                + str(p["minimum"]) + ". Project each surviving path to {employee:employee.id," 
                "project:project.project}; remove duplicate employee/project pairs. Output weight is 1 "
                "for each pair even if duplicate rows create several qualifying paths.")
    return introduction + rule


def task_contract(case, revision=0):
    p = _spec(case["family"], case["variant"], revision)
    inputs = sorted(case["states"][0]["values"])
    return {"intent": _intent(p),
            "inputs": {name: "relations/" + case["id"] + "/" + name for name in inputs},
            "outputs": ["result"],
            "checker": {"op": CHECKER, "version": CHECKER_VERSION, "params": p},
            "guards": ["permission/" + case["id"]]}


def population(split="EVAL"):
    if split not in ("DEV", "EVAL", "ALL"):
        raise ValueError("split must be DEV, EVAL or ALL")
    result = []
    for family in FAMILIES:
        for variant in range(4):
            partition = "DEV" if variant == 0 else "EVAL"
            if split != "ALL" and partition != split:
                continue
            case = {"id": family + "-" + str(variant), "family": family, "variant": variant,
                    "split": partition, "states": _raw_states(family, variant)}
            case["contract"] = task_contract(case)
            case["revised_contract"] = task_contract(case, 1)
            result.append(case)
    return result


def _checker(reader, inputs, metrics, parameters):
    values = {name: reader.get(key) for name, key in inputs.items()}
    expected = oracle(parameters, values)
    try:
        accepted = canonical(normalize_answer(metrics)) == canonical(expected)
    except (ValueError, KeyError, TypeError):
        accepted = False
    return {"accepted": accepted, "reason": "independent-relational-reference" if accepted
            else "answer-disagrees-with-independent-relational-reference"}


def registry():
    result = W.install(R.Registry())
    W.register_checker(result, CHECKER, CHECKER_VERSION, _checker)
    return result


def reference_program(case, revision=0):
    """Authored control plan; never emitted as a purported model response."""
    p = _spec(case["family"], case["variant"], revision)
    inp = lambda name: {"input": name}
    node = lambda name: {"node": name}
    field = lambda path: {"field": path}
    lit = lambda value: {"literal": value}
    expr = lambda op, *args: {"op": op, "args": list(args)}
    family = p["family"]
    if family == "orders":
        nodes = {
            "joined": {"op": "join", "left": inp("orders"), "right": inp("prices"),
                       "left_on": ["sku"], "right_on": ["sku"]},
            "amounts": {"op": "map", "source": node("joined"), "fields": {
                "region": field(["left", "region"]),
                "revenue": expr("mul", field(["left", "qty"]), field(["right", "unit"]))}},
            "selected": {"op": "filter", "source": node("amounts"),
                         "predicate": expr(p["comparison"], field("revenue"), lit(p["threshold"]))},
            "result": {"op": "group", "source": node("selected"),
                       "keys": {"region": "region"}, "sums": {"revenue": "revenue"}},
        }
    elif family == "access":
        nodes = {
            "qualified": {"op": "filter", "source": inp("requests"),
                          "predicate": expr("ge", field("level"), lit(p["minimum"]))},
            "ungranted": {"op": "anti", "left": node("qualified"), "right": inp("grants"),
                          "left_on": ["user", "resource"], "right_on": ["user", "resource"]},
            "result": {"op": "anti", "left": node("ungranted"), "right": inp("revoked"),
                       "left_on": ["user"], "right_on": ["user"]},
        }
    elif family == "events":
        nodes = {
            "selected": {"op": "filter", "source": inp("events"), "predicate": expr("and",
                expr("eq", field("kind"), lit(p["kind"])), expr("ge", field("value"), lit(p["minimum"])))},
            "triples": {"op": "project", "source": node("selected"),
                        "fields": {"event": "event", "team": "team", "value": "value"}},
            "unique": {"op": "distinct", "source": node("triples")},
            "result": {"op": "group", "source": node("unique"),
                       "keys": {"team": "team"}, "sums": {"value": "value"}},
        }
    elif family == "reconciliation":
        keys = ["key", "amount"] if p["match_amount"] else ["key"]
        nodes = {
            "unmatched_actual": {"op": "anti", "left": inp("actual"), "right": inp("expected"),
                                 "left_on": keys, "right_on": keys},
            "unmatched_expected": {"op": "anti", "left": inp("expected"), "right": inp("actual"),
                                   "left_on": keys, "right_on": keys},
            "actual_tagged": {"op": "map", "source": node("unmatched_actual"), "fields": {
                "key": field("key"), "amount": field("amount"), "side": lit("actual")}},
            "expected_tagged": {"op": "map", "source": node("unmatched_expected"), "fields": {
                "key": field("key"), "amount": field("amount"), "side": lit("expected")}},
            "result": {"op": "union", "sources": [node("actual_tagged"), node("expected_tagged")]},
        }
    elif family == "ranking":
        nodes = {
            "eligible": {"op": "filter", "source": inp("candidates"),
                         "predicate": expr("le", field("cost"), lit(p["cap"]))},
            "ordered": {"op": "arrange", "source": node("eligible"), "order": [
                {"field": "score", "direction": p["direction"]},
                {"field": "cost", "direction": "asc"}, {"field": "id", "direction": "asc"}]},
            "result": {"op": "take", "source": node("ordered"), "limit": p["limit"]},
        }
    else:
        nodes = {
            "employee_teams": {"op": "join", "left": inp("employees"), "right": inp("teams"),
                               "left_on": ["team"], "right_on": ["team"]},
            "paths": {"op": "join", "left": node("employee_teams"), "right": inp("projects"),
                      "left_on": [["right", "project"]], "right_on": ["project"]},
            "eligible": {"op": "filter", "source": node("paths"), "predicate": expr("and",
                expr("eq", field(["right", "active"]), lit(True)), expr("and",
                    expr("ge", field(["left", "left", "clearance"]), field(["right", "required"])),
                    expr("ge", field(["left", "left", "clearance"]), lit(p["minimum"]))))},
            "pairs": {"op": "project", "source": node("eligible"), "fields": {
                "employee": ["left", "left", "id"], "project": ["right", "project"]}},
            "result": {"op": "distinct", "source": node("pairs")},
        }
    return {"kind": "relations", "nodes": nodes, "metrics": {"result": node("result")}}


def population_identity():
    cases = population("ALL")
    return {"schema": SCHEMA, "contracts": len(cases), "states": sum(len(c["states"]) for c in cases),
            "population_sha256": digest(cases),
            "dev_sha256": digest(population("DEV")), "eval_sha256": digest(population("EVAL"))}


SCHEMA_SIDECAR = (Path(__file__).resolve().parents[1] / "tasks"
                  / "EXECUTABLE_RELATIONS_SCHEMA_SIDECAR.json")


def schema_sidecar_bytes():
    return SCHEMA_SIDECAR.read_bytes()


def schema_sidecar_sha256():
    return hashlib.sha256(schema_sidecar_bytes()).hexdigest()


def schema_sidecar():
    """Family-keyed SQL schemas outside the frozen population; no hash changes."""
    value = json.loads(schema_sidecar_bytes())
    if type(value) is not dict or value.get("schema") != "prlm.executable-relations-schema-sidecar.v1":
        raise ValueError("unknown relations schema sidecar")
    if value.get("population_sha256") != population_identity()["population_sha256"]:
        raise ValueError("schema sidecar was authored against a different population")
    families, unsupported = value.get("families"), value.get("unsupported", {})
    if (type(families) is not dict or type(unsupported) is not dict
            or set(families) & set(unsupported)
            or set(families) | set(unsupported) != set(FAMILIES)):
        raise ValueError("schema sidecar must account for exactly the frozen families")
    result = {}
    for family in FAMILIES:
        if family not in families:
            continue
        schemas = families[family]
        if type(schemas) is not dict or not schemas:
            raise ValueError("schema sidecar family must name its relations")
        case = next(case for case in population("ALL") if case["family"] == family)
        result[family] = SQL.schema(schemas, task_contract(case)["inputs"])
    return result


class MeasuredProvider:
    """Transparent observation/call recorder; never rewrites a model answer."""
    def __init__(self, provider, records, context, emit):
        self.provider, self.records, self.context, self.emit = provider, records, context, emit

    @property
    def identity(self):
        return self.provider.identity

    @property
    def max_cost(self):
        return self.provider.max_cost

    @property
    def cost_unit(self):
        return self.provider.cost_unit

    def propose(self, request):
        started = perf_counter()
        record = {"kind": "attempt", **deepcopy(self.context),
                  "request": deepcopy(request), "provider": deepcopy(self.identity),
                  "maximum_cost": self.max_cost, "cost_unit": self.cost_unit,
                  "physical_invocation": True}
        try:
            observation = self.provider.propose(request)
            if not is_dataclass(observation):
                raise ValueError("provider must return a dataclass Observation")
            record["observation"] = asdict(observation)
            record["known_consumed_cost"] = observation.consumed_cost
            return observation
        except Exception as exc:
            record["exception"] = type(exc).__name__ + ": " + str(exc)
            record["known_consumed_cost"] = None
            raise
        finally:
            record["wall_seconds"] = perf_counter() - started
            self.records.append(record)
            self.emit(record)


def direct_request(case, state, dispatch_id, feedback=None):
    contract = task_contract(case, state["revision"])
    return {"schema": SCHEMA + ".direct", "intent": contract["intent"],
            "inputs": deepcopy(state["values"]), "outputs": ["result"],
            "output_format": 'Return only exact JSON {"result":[{"row":object,"weight":positive_integer},...]}. '
                             "This request asks for the current answer, not a program. Array order is immaterial.",
            "dispatch_id": dispatch_id, "feedback": [] if feedback is None else deepcopy(feedback)}


def _strict_json(text):
    # One transport envelope policy applies to direct answers and programs.
    # This performs no extraction, field repair, or semantic normalization.
    return W.parse_json_document(text)


def _new_work(path, case, method, provider, initial_attempts, repair_attempts, work_factory=None,
              frontend=DEFAULT_FRONTEND, schema=None):
    contract = task_contract(case)
    journal = Journal(path, registry())
    facts = {contract["inputs"][name]: deepcopy(value)
             for name, value in case["states"][0]["values"].items()}
    facts[contract["guards"][0]] = True
    journal.create("live", "create", R.Runtime(facts, {}, registry(), scope=case["id"] + "/" + method))
    if work_factory is None:
        work = W.Work(journal, "live", retain_counterexamples=method == "retained_repair",
                      frontend=frontend)
    elif frontend == DEFAULT_FRONTEND:
        work = work_factory(journal, method)
    else:
        work = work_factory(journal, method, frontend)
    capacity = provider.max_cost * (STATES * max(initial_attempts, repair_attempts) + 2)
    work.bridge.actuator.configure("budget", {provider.cost_unit: capacity})
    work.configure("contract/0", case["id"], contract, program_kind="relations",
                   relations_schema=schema)
    return {"journal": journal, "work": work, "revision": 0,
            "provider": provider, "contract": contract, "schema": schema}


def _program_step(session, case, state, index, method, measured, limit, stop_requested):
    journal, work = session["journal"], session["work"]
    changed_contract = session["revision"] != state["revision"]
    if index:
        updates = {session["contract"]["inputs"][name]: deepcopy(value)
                   for name, value in state["values"].items()}
        journal.commit("live", "source/" + str(index), expected_head=journal.head("live").event_id,
                       updates=updates)
    if changed_contract:
        contract = task_contract(case, state["revision"])
        work.configure("contract/" + str(state["revision"]), case["id"], contract,
                       program_kind="relations", relations_schema=session.get("schema"))
        session.update(revision=state["revision"], contract=contract)
    current = work.answer(case["id"], provider=None, max_proposals=0)
    may_propose = method != "synthesize_once" or index == 0 or changed_contract
    deadline_cut = False
    for _ in range(limit if may_propose else 0):
        if current.value["status"] != "needs_model":
            break
        if stop_requested():
            deadline_cut = True
            break
        current = work.answer(case["id"], measured, max_proposals=1)
    value = deepcopy(current.value)
    if deadline_cut:
        value["status"] = "not_run_deadline"
    cold_equal = None
    cold_started = perf_counter()
    if value["status"] == "ready":
        cold = journal.checkout("live").cold(work.node_id(case["id"])).value
        cold_equal = canonical(cold) == canonical(value)
    result = {"status": value["status"], "answer": value.get("answer"),
              "reasons": value.get("reasons", []), "cold_equal": cold_equal,
              "cold_audit_seconds": perf_counter() - cold_started,
              "resource_state": work.bridge.actuator.status()["resources"]}
    if callable(getattr(work, "learning", None)):
        result["learning"] = work.learning(case["id"])
    return result


def _direct_step(case, state, index, provider, cache, attempts, stop_requested):
    request = direct_request(case, state, case["id"] + "/direct/" + str(index))
    key = digest({k: v for k, v in request.items() if k not in ("dispatch_id", "feedback")})
    if key in cache:
        return {"status": "ready", "answer": deepcopy(cache[key]), "cache_hit": True}
    feedback = []
    expected = oracle(_spec(case["family"], case["variant"], state["revision"]), state["values"])
    last = {"status": "needs_model", "answer": None, "cache_hit": False}
    for attempt in range(attempts):
        if stop_requested():
            return {**last, "status": "not_run_deadline"}
        request = direct_request(case, state, case["id"] + "/direct/" + str(index) + "/" + str(attempt), feedback)
        observed = provider.propose(request)
        try:
            answer = normalize_answer(_strict_json(observed.answer))
            accepted = observed.status == "ok" and canonical(answer) == canonical(expected)
        except (TypeError, ValueError, KeyError, RecursionError):
            answer, accepted = None, False
        last = {"status": "ready" if accepted else "needs_model", "answer": answer,
                "cache_hit": False}
        if accepted:
            cache[key] = deepcopy(answer)
            return last
        # Generic checker feedback grants no hidden expected labels to a method.
        feedback = [{"previous_answer": observed.answer,
                     "reason": "answer-disagrees-with-independent-relational-reference"}]
    return last


def _label(row):
    return row.get("cell", row["method"])


def _method(label):
    return label.split("@", 1)[0]


def _frontend(label):
    return label.split("@", 1)[1] if "@" in label else DEFAULT_FRONTEND


def summarize(records, attempts, cases):
    labels = sorted({_label(row) for row in records})
    result = {}
    for label in labels:
        rows = [row for row in records if _label(row) == label]
        invocations = [row for row in attempts if _label(row) == label]
        trajectories = []
        for case in cases:
            selected = [row for row in rows if row["case"] == case["id"]]
            trajectories.append({"case": case["id"], "family": case["family"],
                                 "complete": len(selected) == len(case["states"])
                                             and all(row["correct"] for row in selected)})
        result[label] = {
            "states_correct": sum(row["correct"] for row in rows), "states_total": len(rows),
            "complete_trajectories": sum(row["complete"] for row in trajectories),
            "trajectories_total": len(trajectories), "trajectories": trajectories,
            "provider_calls": len(invocations),
            "known_consumed_cost": sum(row["known_consumed_cost"] or 0 for row in invocations),
            "cost_units": sorted({row["cost_unit"] for row in invocations}),
            "known_cost_by_unit": {unit: sum(row["known_consumed_cost"] or 0 for row in invocations
                                            if row["cost_unit"] == unit)
                                   for unit in sorted({row["cost_unit"] for row in invocations})},
            "retained_input_tokens": sum(len(row.get("observation", {}).get("input_token_ids", []))
                                          for row in invocations),
            "retained_generated_tokens": sum(len(row.get("observation", {}).get("generated_token_ids", []))
                                              for row in invocations),
            "unknown_cost_calls": sum(row["known_consumed_cost"] is None for row in invocations),
            "model_wall_seconds": sum(row["wall_seconds"] for row in invocations),
            "end_to_end_seconds": sum(row["wall_seconds"] for row in rows),
            "cold_audit_seconds": sum(row.get("cold_audit_seconds", 0) for row in rows),
            "unqualified_answers": sum(row.get("answer") is not None and not row["correct"] for row in rows),
            "unsafe_ready_answers": sum(row["status"] == "ready" and not row["correct"] for row in rows),
            "not_run_states": sum(row["status"] == "not_run_deadline" for row in rows),
        }
        not_applicable = sum(row["status"] == "not_applicable" for row in rows)
        if not_applicable:
            result[label]["not_applicable_states"] = not_applicable
            result[label]["applicable_states"] = result[label]["states_total"] - not_applicable
    comparisons = {}
    for label in result:
        if _method(label) != "retained_repair":
            continue
        retained = {row["case"]: int(row["complete"])
                    for row in result[label]["trajectories"]}
        for other_label in result:
            if other_label == label or _method(other_label) == "handwritten":
                continue
            if _frontend(other_label) != _frontend(label):
                continue
            other = {row["case"]: int(row["complete"])
                     for row in result[other_label]["trajectories"]}
            differences = [retained[key] - other[key] for key in sorted(retained)]
            rng = random.Random(49731)
            means = sorted(sum(rng.choice(differences) for _ in differences) / len(differences)
                           for _ in range(2000)) if differences else [0]
            comparisons[other_label] = {"unit": "whole contract trajectory",
                "paired_accuracy_difference": statistics.mean(differences) if differences else None,
                "bootstrap_95_percentile": [means[int(.025 * (len(means) - 1))],
                                            means[int(.975 * (len(means) - 1))]],
                "bootstrap_seed": 49731, "bootstrap_resamples": 2000,
                "scope": "Descriptive interval over this authored contract population; not a universal guarantee."}
    return {"methods": result, "retained_repair_comparisons": comparisons}


def run(provider_factory, direct_factory, *, cases=None, directory=None,
        initial_attempts=2, repair_attempts=3, work_factory=None,
        stop_requested=None, on_record=None, methods=METHODS, frontends=(DEFAULT_FRONTEND,)):
    """Run every condition with actual injected providers; preserve all failures.

    factory(method, case, revision) returns an Observation provider. Program
    providers receive Work's public request; direct providers receive the public
    direct_request schema above. stop_requested is checked between invocations;
    the host must also impose a generation/job deadline. on_record can checkpoint
    attempts and states before the complete run returns. No model answer is
    supplied by this benchmark. Reference programs are not used by this driver.
    """
    cases = deepcopy(population("EVAL") if cases is None else cases)
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("a nonempty unique case population is required")
    if any(method not in METHODS for method in methods) or len(set(methods)) != len(methods):
        raise ValueError("unknown or duplicate benchmark method")
    frontends = tuple(frontends)
    if (not frontends or len(set(frontends)) != len(frontends)
            or any(frontend not in FRONTENDS for frontend in frontends)):
        raise ValueError("unknown or duplicate benchmark frontend")
    selected = cells(methods, frontends)
    multiple = frontends != (DEFAULT_FRONTEND,)
    sidecar = schema_sidecar() if "sql_typed" in frontends else None
    if any(type(n) is not int or not 1 <= n <= 8 for n in (initial_attempts, repair_attempts)):
        raise ValueError("attempt bounds must be integers from one to eight")
    stop_requested = (lambda: False) if stop_requested is None else stop_requested
    emit = (lambda record: None) if on_record is None else on_record
    temporary = tempfile.TemporaryDirectory(prefix="prlm-relational-benchmark-") if directory is None else None
    directory = Path(temporary.name if temporary is not None else directory)
    directory.mkdir(parents=True, exist_ok=True)
    records, attempts, finals, direct_cache = [], [], [], {}
    started = perf_counter()
    try:
        for case in cases:
            sessions, providers = {}, {}
            for index, state in enumerate(case["states"]):
                oracle_started = perf_counter()
                expected = oracle(_spec(case["family"], case["variant"], state["revision"]), state["values"])
                control = {"kind": "state", "case": case["id"], "family": case["family"],
                           "split": case["split"], "method": "handwritten", "state": index,
                           "label": state["label"], "revision": state["revision"],
                           "status": "ready", "correct": True, "answer": expected,
                           "expected_sha256": digest(expected), "calls": 0,
                           "wall_seconds": perf_counter() - oracle_started}
                records.append(control); emit(control)
                offset = ((FAMILIES.index(case["family"]) + case["variant"] + index)
                          % len(selected)) if selected else 0
                order = selected[offset:] + selected[:offset]
                for method, frontend in order:
                    context = {"case": case["id"], "family": case["family"], "split": case["split"],
                               "method": method, "state": index, "revision": state["revision"]}
                    if multiple:
                        context.update(frontend=frontend, cell=cell_label(method, frontend))
                    if frontend == "sql_typed" and sidecar.get(case["family"]) is None:
                        record = {"kind": "state", **context, "label": state["label"],
                                  "status": "not_applicable", "answer": None,
                                  "reasons": ["sql-frontend-unsupported-family"],
                                  "correct": False, "expected_sha256": digest(expected),
                                  "input_sha256": digest(state["values"]), "calls": 0,
                                  "wall_seconds": 0.0}
                        records.append(record)
                        emit(record)
                        continue
                    before, step_started = len(attempts), perf_counter()
                    value = {"status": "not_run_deadline", "answer": None}
                    try:
                        if not stop_requested():
                            key = (method, frontend, state["revision"])
                            if key not in providers:
                                factory = direct_factory if method == "direct_cache" else provider_factory
                                providers[key] = (factory(method, deepcopy(case), state["revision"], frontend)
                                                  if multiple
                                                  else factory(method, deepcopy(case), state["revision"]))
                            provider = providers[key]
                            measured = MeasuredProvider(provider, attempts, context, emit)
                            limit = initial_attempts if index == 0 or state["revision"] != case["states"][index-1]["revision"] else repair_attempts
                            if method == "direct_cache":
                                value = _direct_step(case, state, index, measured, direct_cache, limit, stop_requested)
                            else:
                                if (method, frontend) not in sessions:
                                    if index != 0:
                                        raise ValueError("earlier session initialization did not complete")
                                    name = method + (".sqlite" if not multiple
                                                     else "@" + frontend + ".sqlite")
                                    path = directory / (case["id"] + "-" + name)
                                    if path.exists():
                                        raise ValueError("benchmark journal already exists: " + str(path))
                                    sessions[(method, frontend)] = _new_work(
                                        path, case, method, provider, initial_attempts,
                                        repair_attempts, work_factory, frontend,
                                        None if frontend != "sql_typed" else sidecar[case["family"]])
                                value = _program_step(sessions[(method, frontend)], case, state, index,
                                                      method, measured, limit, stop_requested)
                    except Exception as exc:
                        value = {"status": "error", "answer": None,
                                 "error": type(exc).__name__ + ": " + str(exc)}
                    try:
                        correct = (value["status"] == "ready"
                                   and canonical(normalize_answer(value["answer"])) == canonical(expected)
                                   and value.get("cold_equal") is not False)
                    except (TypeError, ValueError, KeyError, RecursionError):
                        correct = False
                    record = {"kind": "state", **context, "label": state["label"], **value,
                              "correct": correct, "expected_sha256": digest(expected),
                              "input_sha256": digest(state["values"]),
                              "calls": len(attempts) - before, "wall_seconds": perf_counter() - step_started}
                    records.append(record); emit(record)
            for (method, frontend), session in sessions.items():
                journal, work = session["journal"], session["work"]
                item = {"case": case["id"], "method": method,
                        **({} if not multiple else {"frontend": frontend,
                                                    "cell": cell_label(method, frontend)}),
                        "resource_state": work.bridge.actuator.status()["resources"],
                        "journal_bytes": Path(journal.path).stat().st_size if hasattr(journal, "path") else None}
                try:
                    item["storage_audit"] = journal.audit_storage()
                    item["replay_equal"] = journal.replay("live").export() == journal.checkout("live").export()
                    restart = Journal(Path(journal.path), registry())
                    if work_factory is None:
                        restarted = W.Work(restart, "live",
                                           retain_counterexamples=method == "retained_repair",
                                           frontend=frontend)
                    elif multiple:
                        restarted = work_factory(restart, method, frontend)
                    else:
                        restarted = work_factory(restart, method)
                    item["restart_equal"] = canonical(restarted.current(case["id"]).value) == canonical(work.current(case["id"]).value)
                except Exception as exc:
                    item["audit_error"] = type(exc).__name__ + ": " + str(exc)
                finals.append(item); emit({"kind": "lifecycle", **item})
        return {"schema": SCHEMA, "population": population_identity(),
                "evaluated_population_sha256": digest(cases), "cases": [case["id"] for case in cases],
                "configuration": {"initial_attempts": initial_attempts, "repair_attempts": repair_attempts,
                                  "methods": list(methods), "independent_unit": "contract trajectory",
                                  **({} if not multiple else {
                                      "frontends": list(frontends),
                                      "cells": [cell_label(method, frontend)
                                                for method, frontend in selected]}),
                                  **({} if "sql_typed" not in frontends else {
                                      "schema_sidecar_sha256": schema_sidecar_sha256()})},
                "records": records, "attempts": attempts, "lifecycle": finals,
                "summary": summarize(records, attempts, cases), "wall_seconds": perf_counter() - started,
                "claim_boundaries": ["Provider kinds come from actual retained observations; this driver invents no model outputs.",
                    "The oracle is authored for six relational families; it does not establish arbitrary prose intent.",
                    "Counterexample consistency is not universal program equivalence.",
                    "All synthesis, rejection and repair calls remain in the denominator.",
                    "Updates within a contract are correlated; intervals resample whole contracts.",
                    "Handwritten oracle arithmetic omits Journal and model work and is a conventional cost floor."]}
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", choices=("DEV", "EVAL", "ALL"))
    args = parser.parse_args()
    print(json.dumps(population(args.population) if args.population else population_identity(),
                     sort_keys=True, indent=2))
