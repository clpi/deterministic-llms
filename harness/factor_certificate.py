"""Independent local coverage checks for scoped factor certificates.

Reconstructs every declared leaf and visited compatible pair, checks each
retained row is attainable, and requires a sound same-separator cover. It does
not call FactorPolicy.solve, _plan, _prune, _join, _leaf or the additive pruner.
The recorded source observations remain premises; current/cold Runtime audits
separately bind those observations to the current application.
"""
from __future__ import annotations

from fractions import Fraction
import math

import incremental_runtime as R
import incremental_policy as P
import incremental_factor_policy as F
import residual_search as S


def _decomposition(spec):
    leaves = [("factor", name, list(spec["factor_scopes"][name])) for name in spec["order"]]
    used = {v for _, _, scope in leaves for v in scope}
    leaves.extend(("domain", v, [v]) for v in spec["variables"] if v not in used)
    if not leaves:
        leaves = [("unit", None, [])]
    occurrences = {v: {i for i, (_, _, scope) in enumerate(leaves) if v in scope} for v in spec["variables"]}
    result = {}

    def visit(indices, path):
        owned = set(indices)
        variables = sorted({v for i in indices for v in leaves[i][2]})
        separator = [v for v in variables if occurrences[v] - owned]
        node = {"variables": variables, "separator": separator, "owned": sorted(owned)}
        if len(indices) == 1:
            node.update(kind=leaves[indices[0]][0], source=leaves[indices[0]][1])
        else:
            mid = len(indices) // 2
            visit(indices[:mid], path + "0")
            visit(indices[mid:], path + "1")
            node.update(kind="join", left=path + "0", right=path + "1")
            left, right = result[path + "0"], result[path + "1"]
            P.require(not set(left["owned"]) & set(right["owned"])
                      and set(left["owned"]) | set(right["owned"]) == owned,
                      "factor ownership is not a disjoint covering split")
            overlap = set(left["variables"]) & set(right["variables"])
            P.require(overlap <= set(left["separator"]) & set(right["separator"]),
                      "child boundary omits a variable read across the join")
        result[path] = node
    visit(list(range(len(leaves))), "r")
    return result


def _covers(a, b, node, spec):
    if any(a["assignment"][v] != b["assignment"][v] for v in node["separator"]):
        return False
    av = {m: P.rational(a["values"][m]) * (1 if d == "min" else -1) for m, d in spec["metrics"].items()}
    bv = {m: P.rational(b["values"][m]) * (1 if d == "min" else -1) for m, d in spec["metrics"].items()}
    if any(av[m] > bv[m] for m in av):
        return False
    observer = spec["observer"]
    if observer is not None:
        if any(av[m] != bv[m] for m in observer["protected"]):
            return False
        if not any(av[m] < bv[m] for m in observer["public"]):
            return tuple(a["assignment"][v] for v in node["variables"]) <= tuple(b["assignment"][v] for v in node["variables"])
    return True


def _check_rows(kept, candidates, node, spec):
    P.require(type(kept) is list, "finite retained rows required")
    identities = set()
    for item in kept:
        P.require(type(item) is dict and set(item) == {"separator", "values", "assignment", "equivalent_count"},
                  "exact retained row required")
        assignment = item["assignment"]
        P.require(type(assignment) is dict and set(assignment) == set(node["variables"])
                  and all(o in spec["variables"][v] for v, o in assignment.items()), "retained witness escapes its local variables")
        P.require(set(item["values"]) == set(spec["metrics"]), "retained metric inventory differs")
        for value in item["values"].values(): P.rational(value)
        P.require(item["separator"] == {v: assignment[v] for v in node["separator"]}, "wrong projected boundary")
        identity = R.canonical(assignment)
        P.require(identity not in identities, "duplicate retained assignment")
        identities.add(identity)
        P.require(any(c["assignment"] == assignment and c["values"] == item["values"] for c in candidates),
                  "retained row is not an attainable factor composition")
        tied = [c for c in candidates if c["values"] == item["values"]
                and all(c["assignment"][v] == assignment[v] for v in node["separator"])]
        P.require(type(item["equivalent_count"]) is int and item["equivalent_count"] > 0
                  and item["equivalent_count"] == sum(c["equivalent_count"] for c in tied), "incorrect equal-vector multiplicity")
        P.require(tuple(assignment[v] for v in node["variables"]) == min(
            tuple(c["assignment"][v] for v in node["variables"]) for c in tied), "noncanonical equal-vector witness")
    for i, left in enumerate(kept):
        for right in kept[i + 1:]:
            P.require(not _covers(left, right, node, spec) and not _covers(right, left, node, spec),
                      "retained rows are redundant under the declared observer")
    for candidate in candidates:
        P.require(any(_covers(item, candidate, node, spec) for item in kept), "uncovered local assignment or visited pair")
    ordered = sorted(kept, key=lambda item: (
        tuple(item["assignment"][v] for v in node["separator"]),
        tuple(P.rational(item["values"][m]) * (1 if spec["metrics"][m] == "min" else -1) for m in spec["metrics"]),
        tuple(item["assignment"][v] for v in node["variables"])))
    P.require(kept == ordered, "noncanonical retained table order")


def verify_factor_certificate(certificate, *, expected_inputs=None):
    from residual_specialization import _ReplayReader
    c = R.clone(certificate)
    P.require(type(c) is dict and set(c) == {"schema", "snapshot_sha256", "revision", "root", "frontier", "nodes", "sources", "claim"}
              and c["schema"] == F.SCHEMA, "exact factor certificate required")
    root = R.Receipt.from_record(c["root"])
    suffix = "/factor/selection"
    P.require(root.node_id.endswith(suffix), "factor selection node required")
    namespace = root.node_id[:-len(suffix)]
    receipts = []

    def receipt(record, key, definition=None):
        value = R.Receipt.from_record(record)
        P.require(value.node_id == key and value.scope == root.scope
                  and value.revision == c["revision"] and value.snapshot_sha256 == c["snapshot_sha256"]
                  and value.definition == (None if definition is None else definition.identity),
                  "factor receipt has another node, interpreter or evidence cut")
        receipts.append(value)
        return value

    P.require(set(c["sources"]) == {"spec", "preference", "limits"}, "factor configuration inventory differs")
    sources = {k: receipt(v, F._key(namespace, k)) for k, v in c["sources"].items()}
    spec = F._spec(sources["spec"].value)
    plan = _decomposition(spec)
    P.require(set(c["nodes"]) == set(plan) and c["frontier"] == c["nodes"]["r"], "factor tree inventory differs")
    if expected_inputs is not None:
        P.require(set(expected_inputs) == set(spec["factor_scopes"]), "factor input inventory differs")
    tables, pairs, leaf_rows = {}, 0, 0
    for path in sorted(plan, key=lambda p: (-len(p), p)):
        node = plan[path]
        record = receipt(c["nodes"][path], F._key(namespace, "tree", path),
                         R.Definition(F.VALUE_OP, F.VERSION, {"namespace": namespace, "path": path}))
        read = _ReplayReader(record)
        P.require(read.get(F._key(namespace, "spec")) == spec, "node observes another factor interpretation")
        candidates, unknown, waiting, processed, total = [], 0, [], 0, 0
        if node["kind"] == "factor":
            raw = read.get(F._key(namespace, "input", node["source"]))
            if expected_inputs is not None:
                P.require(raw == expected_inputs[node["source"]], "leaf observes another source table")
            source = F._factor(raw, spec["variables"], spec["metrics"])
            P.require(source["scope"] == node["variables"], "source table escapes its declared scope")
            unknown = math.prod(len(spec["variables"][v]) for v in source["scope"]) - len(source["rows"]) if source["default"] == "unknown" else 0
            for item in source["rows"]:
                leaf_rows += 1
                status = item["status"]
                if status != "ineligible":
                    guards = [read.get(k) for k in item["guards"]]
                    P.require(all(g is None or type(g) is bool for g in guards), "invalid guard observation")
                    if any(g is False for g in guards): status = "ineligible"
                    elif any(g is None for g in guards): status = "unknown"
                if status == "unknown": unknown += 1
                elif status == "eligible": candidates.append({"assignment": item["assignment"], "values": item["metrics"], "equivalent_count": 1})
            complete = unknown == 0
        elif node["kind"] == "join":
            left, right = tables[node["left"]], tables[node["right"]]
            P.require(read.get(F._key(namespace, "tree", node["left"])) == left
                      and read.get(F._key(namespace, "tree", node["right"])) == right, "join observes another child table")
            budget = read.get(F._key(namespace, "budget", path))
            P.require(budget is None or type(budget) is int and budget >= 0, "invalid visited-pair budget")
            if not left["complete"] or not right["complete"]:
                complete, total = False, None
                waiting = [child["path"] for child in (left, right) if not child["complete"]]
            else:
                total = len(left["rows"]) * len(right["rows"])
                processed = total if budget is None else min(total, budget)
                pairs += processed
                shared = set(left["variables"]) & set(right["variables"])
                width = len(right["rows"])
                for index in range(processed):
                    a, b = left["rows"][index // width], right["rows"][index % width]
                    if all(a["assignment"][v] == b["assignment"][v] for v in shared):
                        candidates.append({"assignment": {**a["assignment"], **b["assignment"]},
                            "values": {m: P.encoded(P.rational(a["values"][m]) + P.rational(b["values"][m])) for m in spec["metrics"]},
                            "equivalent_count": a["equivalent_count"] * b["equivalent_count"]})
                complete = processed == total
        else:
            zero = {m: 0 for m in spec["metrics"]}
            assignments = [{node["source"]: o} for o in spec["variables"][node["source"]]] if node["kind"] == "domain" else [{}]
            candidates = [{"assignment": a, "values": zero, "equivalent_count": 1} for a in assignments]
            complete = True
        read.finish()
        value = record.value
        P.require(type(value) is dict and "rows" in value, "factor table value required")
        _check_rows(value["rows"], candidates, node, spec)
        expected = {"schema": F.NODE_SCHEMA, "path": path, "variables": node["variables"], "separator": node["separator"],
                    "rows": value["rows"], "complete": complete,
                    "status": ("exact" if complete else "partial") if value["rows"] else ("infeasible" if complete else "unknown"),
                    "processed_pairs": processed, "total_pairs": total, "unknown_factor_rows": unknown,
                    "waiting_for": waiting, "retained_assignment_count": sum(r["equivalent_count"] for r in value["rows"])}
        P.require(value == expected, "incorrect factor progress, closure or feasibility claim")
        tables[path] = value
    root = receipt(c["root"], F._key(namespace, "selection"), R.Definition(F.SELECT_OP, F.VERSION, {"namespace": namespace}))
    read = _ReplayReader(root)
    expected = F._selection(read, {"namespace": namespace})
    read.finish()
    P.require(root.value == expected, "factor selection differs from current retained table")
    claim = {"complete": expected["complete"], "finite_domain_optimum_established": expected["complete"] and expected["selected"] is not None,
             "infeasible_established": expected["status"] == "infeasible", "external_model_truth": False, "unbounded_optimality": False}
    P.require(c["claim"] == claim, "incorrect factor conclusion")
    S._check_receipt_cut(receipts)
    return {"verified": True, "nodes": len(plan), "visited_pairs_checked": pairs, "factor_rows_checked": leaf_rows,
            "complete": expected["complete"], "global_coverage_from_local_checks": expected["complete"]}
