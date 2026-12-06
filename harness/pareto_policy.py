"""Exact finite additive Pareto optimization with checked safe pruning.

Recovery note: reconstructed from retained implementation transcripts after an
unrequested scratch reset. Its scientific scope and finite domain are unchanged;
recomputed evidence must retain its own new source hash.
"""
from __future__ import annotations
import argparse
from bisect import bisect_left, bisect_right
from copy import deepcopy
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

SCHEMA = "prlm.pareto-policy.v1"
CLAIM = "Exact nondominated metric vectors and all tied policy classes in this declared finite additive domain only."
BOUND_SCOPE = "Coordinate bounds for a completion of each retained prefix; optimistic coordinates need not be jointly attainable."


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def natural(value):
    return type(value) is int and value >= 0


def validate_domain(domain):
    require(isinstance(domain, dict) and set(domain) == {"schema", "composition", "metrics", "groups", "context"},
            "domain must declare exactly schema, composition, metrics, groups, context")
    require(domain["schema"] == SCHEMA and domain["composition"] == "independent_sum",
            "only independent additive groups are supported; coupled/non-additive effects require a different proof")
    metrics = domain["metrics"]
    require(isinstance(metrics, list) and metrics and all(isinstance(m, str) and m for m in metrics)
            and len(set(metrics)) == len(metrics), "unique nonempty minimized metric names required")
    require(isinstance(domain["context"], dict), "explicit measurement context required")
    require(isinstance(domain["groups"], list) and domain["groups"], "finite nonempty group list required")
    group_ids = []
    for group in domain["groups"]:
        require(isinstance(group, dict) and set(group) == {"id", "options"}, "invalid group schema")
        require(isinstance(group["id"], str) and group["id"], "stable group ID required")
        group_ids.append(group["id"])
        require(isinstance(group["options"], list) and group["options"], "every group must enumerate all its options")
        ids = []
        for option in group["options"]:
            require(isinstance(option, dict) and set(option) == {"id", "values", "payload"}, "invalid option schema")
            require(isinstance(option["id"], str) and option["id"], "stable option ID required")
            require(isinstance(option["values"], list) and len(option["values"]) == len(metrics)
                    and all(natural(v) for v in option["values"]), "metrics must be exact nonnegative integers")
            require(isinstance(option["payload"], dict), "option payload must be a dictionary")
            ids.append(option["id"])
        require(len(set(ids)) == len(ids), "duplicate option ID")
    require(len(set(group_ids)) == len(group_ids), "duplicate group ID")
    canonical(domain)
    out = deepcopy(domain)
    for group in out["groups"]:
        group["options"].sort(key=lambda option: option["id"])
    return out


def weakly_dominates(left, right):
    return len(left) == len(right) and all(a <= b for a, b in zip(left, right))


def _expand(frontier, options):
    return [{"values": [a + b for a, b in zip(parent["values"], option["values"])],
             "choices": parent["choices"] + [option["id"]]}
            for parent in frontier for option in options]


def _prune(candidates):
    order = sorted(range(len(candidates)), key=lambda i: (candidates[i]["values"], candidates[i]["choices"]))
    kept, cover = [], [None] * len(candidates)
    three = len(candidates[0]["values"]) == 3
    if three:
        coordinates = sorted({row["values"][1] for row in candidates})
        tree = [None] * (len(coordinates) + 1)
    for index in order:
        values, witness = candidates[index]["values"], None
        if three:
            position, best = bisect_right(coordinates, values[1]), None
            while position:
                item = tree[position]
                if item is not None and (best is None or item < best):
                    best = item
                position -= position & -position
            if best is not None and best[0] <= values[2]:
                witness = best[1]
        else:
            witness = next((j for j, k in enumerate(kept)
                            if weakly_dominates(candidates[k]["values"], values)), None)
        if witness is None:
            witness = len(kept)
            kept.append(index)
            if three:
                position = bisect_left(coordinates, values[1]) + 1
                item = (values[2], witness)
                while position < len(tree):
                    if tree[position] is None or item < tree[position]:
                        tree[position] = item
                    position += position & -position
        cover[index] = witness
    return kept, cover


def _stage(frontier, group):
    candidates = _expand(frontier, group["options"])
    kept, cover = _prune(candidates)
    aliases = [[] for _ in kept]
    for index, witness in enumerate(cover):
        if candidates[index]["values"] == candidates[kept[witness]]["values"]:
            aliases[witness].append(index)
    states, width = [], len(group["options"])
    for index, equal in zip(kept, aliases):
        states.append(dict(candidates[index], equivalent_count=sum(frontier[i // width]["equivalent_count"] for i in equal)))
    return {"group_id": group["id"], "candidate_count": len(candidates), "kept_indices": kept,
            "cover": cover, "equivalent_candidates": aliases, "frontier": states}


def solve(domain, *, previous=None, max_expansions=None):
    domain = validate_domain(domain)
    require(max_expansions is None or natural(max_expansions), "invalid search expansion budget")
    frontier = [{"values": [0] * len(domain["metrics"]), "choices": [], "equivalent_count": 1}]
    stages = []
    if previous is not None:
        verify_certificate(previous)
        old = previous["domain"]
        if old["metrics"] == domain["metrics"] and old["context"] == domain["context"]:
            for before, after, stage in zip(old["groups"], domain["groups"], previous["stages"]):
                if before != after:
                    break
                stages.append(deepcopy(stage))
            if stages:
                frontier = stages[-1]["frontier"]
    reused, new_expansions = len(stages), 0
    for group in domain["groups"][reused:]:
        needed = len(frontier) * len(group["options"])
        if max_expansions is not None and new_expansions + needed > max_expansions:
            break
        stage = _stage(frontier, group)
        stages.append(stage)
        frontier = stage["frontier"]
        new_expansions += needed
    count = lambda gs: math.prod(len(g["options"]) for g in gs)
    closed = len(stages) == len(domain["groups"])
    remaining = domain["groups"][len(stages):]
    bounds = {"lower_added": [sum(min(o["values"][j] for o in g["options"]) for g in remaining) for j in range(len(domain["metrics"]))],
              "upper_added": [sum(max(o["values"][j] for o in g["options"]) for g in remaining) for j in range(len(domain["metrics"]))],
              "scope": BOUND_SCOPE}
    result = {"schema": SCHEMA, "domain": domain, "domain_sha256": digest(domain),
              "status": "closed" if closed else "unresolved", "complete": closed, "claim_scope": CLAIM,
              "stages": stages, "frontier": frontier,
              "domain_configurations": count(domain["groups"]),
              "covered_prefix_configurations": count(domain["groups"][:len(stages)]),
              "unresolved_groups": [g["id"] for g in remaining], "remaining_coordinate_bounds": bounds,
              "reused_stages": reused, "new_expansions": new_expansions,
              "total_expansions": sum(s["candidate_count"] for s in stages)}
    result["certificate_sha256"] = digest(result)
    verify_certificate(result)
    return result


def verify_certificate(certificate, expected_domain=None):
    """Rebuild all expansions and verify coverage without trusting the solver.

    Does not call solve, _expand, _prune, _stage or weakly_dominates.
    """
    require(certificate.get("schema") == SCHEMA, "unknown certificate schema")
    require(certificate.get("certificate_sha256") == digest({k: v for k, v in certificate.items() if k != "certificate_sha256"}), "certificate digest mismatch")
    domain = validate_domain(certificate["domain"])
    require(domain == certificate["domain"] and digest(domain) == certificate["domain_sha256"], "noncanonical or mismatched domain")
    if expected_domain is not None:
        require(domain == validate_domain(expected_domain), "certificate does not cover the independently supplied domain")
    stages = certificate["stages"]
    require(isinstance(stages, list) and len(stages) <= len(domain["groups"]), "invalid stage count")
    previous = [{"values": [0] * len(domain["metrics"]), "choices": [], "equivalent_count": 1}]
    total = 0
    for group, stage in zip(domain["groups"], stages):
        expected = []
        for parent in previous:
            for option in group["options"]:
                expected.append({"values": [parent["values"][j] + option["values"][j] for j in range(len(domain["metrics"]))],
                                 "choices": parent["choices"] + [option["id"]]})
        require(stage["group_id"] == group["id"] and stage["candidate_count"] == len(expected), "stage expansion is incomplete")
        kept, cover = stage["kept_indices"], stage["cover"]
        require(isinstance(kept, list) and kept and len(set(kept)) == len(kept)
                and all(natural(i) and i < len(expected) for i in kept), "invalid retained candidate indices")
        require(len(cover) == len(expected) and all(natural(i) and i < len(kept) for i in cover), "missing or invalid coverage witness")
        selected = [expected[i] for i in kept]
        require(selected == sorted(selected, key=lambda r: (r["values"], r["choices"])), "frontier is not canonically ordered")
        for i, left in enumerate(selected):
            for right in selected[i + 1:]:
                require(not all(a <= b for a, b in zip(left["values"], right["values"]))
                        and not all(b <= a for a, b in zip(left["values"], right["values"])), "retained vectors are equal or dominated")
        equal = [[] for _ in selected]
        for i, witness in enumerate(cover):
            target = selected[witness]
            require(all(a <= b for a, b in zip(target["values"], expected[i]["values"])), "unsafe dominance elimination")
            if target["values"] == expected[i]["values"]:
                equal[witness].append(i)
        require(stage["equivalent_candidates"] == equal, "equal-vector policy witnesses are missing")
        rebuilt, width = [], len(group["options"])
        for row, aliases in zip(selected, equal):
            require(aliases and row["choices"] == min(expected[i]["choices"] for i in aliases), "noncanonical tied representative")
            rebuilt.append(dict(row, equivalent_count=sum(previous[i // width]["equivalent_count"] for i in aliases)))
        require(rebuilt == stage["frontier"], "retained values, choices or equivalence counts mismatch")
        previous, total = rebuilt, total + len(expected)
    complete = len(stages) == len(domain["groups"])
    remaining = domain["groups"][len(stages):]
    require(certificate["complete"] is complete and certificate["status"] == ("closed" if complete else "unresolved"), "false closure claim")
    require(certificate["claim_scope"] == CLAIM, "unsupported optimality scope")
    require(certificate["frontier"] == previous and certificate["unresolved_groups"] == [g["id"] for g in remaining], "wrong final frontier/unresolved groups")
    expected_bounds = {"lower_added": [sum(min(o["values"][j] for o in g["options"]) for g in remaining) for j in range(len(domain["metrics"]))],
                       "upper_added": [sum(max(o["values"][j] for o in g["options"]) for g in remaining) for j in range(len(domain["metrics"]))],
                       "scope": BOUND_SCOPE}
    require(certificate["remaining_coordinate_bounds"] == expected_bounds, "wrong unresolved bounds")
    configurations = math.prod(len(g["options"]) for g in domain["groups"])
    prefix = math.prod(len(g["options"]) for g in domain["groups"][:len(stages)])
    require(certificate["domain_configurations"] == configurations and certificate["covered_prefix_configurations"] == prefix
            and certificate["total_expansions"] == total, "wrong coverage/expansion count")
    reused = certificate["reused_stages"]
    require(natural(reused) and reused <= len(stages)
            and certificate["new_expansions"] == sum(s["candidate_count"] for s in stages[reused:]), "wrong incremental expansion count")
    return {"verified": True, "complete": complete, "groups_checked": len(stages),
            "domain_configurations": configurations, "expanded_pairs": total,
            "frontier_vectors": len(previous) if complete else None,
            "equivalent_frontier_configurations": sum(r["equivalent_count"] for r in previous) if complete else None}


def equivalent_configurations(certificate, frontier_index, limit=100):
    verify_certificate(certificate)
    require(natural(frontier_index) and frontier_index < len(certificate["frontier"]), "invalid frontier index")
    require(natural(limit), "invalid witness limit")
    def visit(stage_number, index):
        if stage_number < 0:
            yield []
            return
        stage = certificate["stages"][stage_number]
        options = certificate["domain"]["groups"][stage_number]["options"]
        for candidate in stage["equivalent_candidates"][index]:
            parent, option = divmod(candidate, len(options))
            for earlier in visit(stage_number - 1, parent):
                yield earlier + [options[option]["id"]]
    return list(itertools.islice(visit(len(certificate["stages"]) - 1, frontier_index), limit))


def choose(certificate, query):
    verify_certificate(certificate)
    require(certificate["complete"], "search is unresolved; full-domain selection is unavailable")
    require(isinstance(query, dict) and set(query) == {"upper_bounds", "lexicographic_minimize"}, "unsupported query/coupling schema")
    metrics, ordering = certificate["domain"]["metrics"], query["lexicographic_minimize"]
    require(isinstance(ordering, list) and len(ordering) == len(metrics) and set(ordering) == set(metrics), "objective must minimize each metric exactly once")
    require(isinstance(query["upper_bounds"], list), "upper bounds must be a finite list")
    for bound in query["upper_bounds"]:
        require(isinstance(bound, dict) and set(bound) == {"coefficients", "maximum"}
                and isinstance(bound["coefficients"], list) and len(bound["coefficients"]) == len(metrics)
                and all(natural(v) for v in bound["coefficients"]) and natural(bound["maximum"]), "only nonnegative linear upper constraints are supported")
    feasible = [row for row in certificate["frontier"] if all(sum(a*b for a,b in zip(bound["coefficients"], row["values"])) <= bound["maximum"] for bound in query["upper_bounds"])]
    selected = min(feasible, key=lambda row: tuple(row["values"][metrics.index(m)] for m in ordering) + tuple(row["choices"])) if feasible else None
    return {"domain_sha256": certificate["domain_sha256"], "certificate_sha256": certificate["certificate_sha256"],
            "query": deepcopy(query), "feasible_frontier_vectors": len(feasible), "selected": deepcopy(selected),
            "finite_domain_optimum_established": selected is not None, "feasible": selected is not None,
            "statistical_or_universal_optimality": False}


def _write(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("solve")
    build.add_argument("domain"); build.add_argument("output")
    build.add_argument("--previous"); build.add_argument("--max-expansions", type=int)
    check = commands.add_parser("check")
    check.add_argument("certificate"); check.add_argument("--domain")
    select = commands.add_parser("choose")
    select.add_argument("certificate"); select.add_argument("query")
    args = parser.parse_args()
    read = lambda path: json.loads(Path(path).read_text())
    if args.command == "solve":
        result = solve(read(args.domain), previous=read(args.previous) if args.previous else None, max_expansions=args.max_expansions)
        _write(args.output, result)
        print(canonical(verify_certificate(result)))
        return 0 if result["complete"] else 2
    result = (verify_certificate(read(args.certificate), read(args.domain) if args.domain else None)
              if args.command == "check" else choose(read(args.certificate), read(args.query)))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
