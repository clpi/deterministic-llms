"""Persistent incremental policy closure over the existing exact Pareto engine.

Policy changes reuse verified unchanged prefixes. Query-only changes reuse the
entire finite frontier. Incomplete optimization exposes no current optimum.
Every published revision retains its domain, certificate, dependency context and
selection; historical revisions remain available for explicit rollback.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import live_context as C
import pareto_policy as P


def write_once(path, value):
    path = Path(path)
    raw = C.canonical(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise C.IntegrityError("immutable policy revision already has different bytes")
        return
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("xb") as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    try:
        os.link(temp, path)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise C.IntegrityError("concurrent policy publication conflict")
    finally:
        temp.unlink(missing_ok=True)


def graph(domain):
    facts = {"contract": {"schema": domain["schema"], "composition": domain["composition"],
                          "metrics": domain["metrics"], "context": domain["context"]}}
    nodes, previous = {}, "contract"
    for i, group in enumerate(domain["groups"]):
        fact, prefix = "group:" + group["id"], "prefix:" + str(i)
        facts[fact] = group
        nodes[prefix] = C.Node((previous, fact), {"operation": "independent_additive_frontier"})
        previous = prefix
    return C.Context(facts, nodes)


class Controller:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.store = C.EvidenceStore(self.directory / "contexts.sqlite")

    def read_revision(self, sha):
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("full policy revision digest required")
        value = json.loads((self.directory / "revisions" / (sha + ".json")).read_bytes())
        if C.digest({k: v for k, v in value.items() if k != "sha256"}) != sha or value.get("sha256") != sha:
            raise C.IntegrityError("policy revision digest mismatch")
        audit = P.verify_certificate(value["certificate"])
        claims = {"finite_domain_only": True, "future_accuracy_guaranteed": False,
                  "all_certificate_stages_reverified": True}
        if (value.get("schema") != "prlm.live-policy.v1" or value.get("audit") != audit
                or value.get("claims") != claims or value.get("historical_selection_is_current") is not False):
            raise C.IntegrityError("policy audit or guarantee scope was changed")
        if value["domain_sha256"] != value["certificate"]["domain_sha256"]:
            raise C.IntegrityError("revision domain mismatch")
        if graph(value["certificate"]["domain"]).sha256 != value["context_sha256"]:
            raise C.IntegrityError("revision dependency context mismatch")
        self.store.restore(value["context_sha256"])
        expected = P.choose(value["certificate"], value["query"]) if value["certificate"]["complete"] else None
        if value["selection"] != expected or value["status"] != ("closed" if expected is not None else "unresolved"):
            raise C.IntegrityError("revision selection is not certified for its current domain")
        return value

    def update(self, domain, query, *, previous=None, max_expansions=None):
        domain = P.validate_domain(domain)
        old = self.read_revision(previous) if previous else None
        context = graph(domain)
        old_context = self.store.restore(old["context_sha256"]) if old else None
        self.store.remember(context, old["context_sha256"] if old else None)
        certificate = P.solve(domain, previous=old["certificate"] if old else None,
                              max_expansions=max_expansions)
        # Independent verification rechecks every certificate stage. Optimization
        # reuse does not imply a constant-time verifier or an authenticated cache.
        audit = P.verify_certificate(certificate, domain)
        selection = P.choose(certificate, query) if certificate["complete"] else None
        # Even an unresolved query must have a supported schema. Validate it
        # separately against a trivial finite domain without exposing a selection.
        if not certificate["complete"]:
            toy = deepcopy(domain)
            toy["groups"] = [{"id": "schema-check", "options": [{"id": "zero",
                             "values": [0]*len(domain["metrics"]), "payload": {}}]}]
            P.choose(P.solve(toy), query)
        result = {"schema": "prlm.live-policy.v1", "parent_revision": previous,
                  "domain_sha256": certificate["domain_sha256"], "context_sha256": context.sha256,
                  "delta": context.delta(old_context) if old_context else None,
                  "status": "closed" if certificate["complete"] else "unresolved",
                  "certificate": certificate, "audit": audit, "query": deepcopy(query),
                  "selection": selection,
                  "historical_selection_is_current": False,
                  "claims": {"finite_domain_only": True, "future_accuracy_guaranteed": False,
                             "all_certificate_stages_reverified": True}}
        result["sha256"] = C.digest(result)
        write_once(self.directory / "revisions" / (result["sha256"] + ".json"), result)
        self.read_revision(result["sha256"])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--previous")
    parser.add_argument("--max-expansions", type=int)
    args = parser.parse_args()
    revision = Controller(args.store).update(json.loads(args.domain.read_text()),
        json.loads(args.query.read_text()), previous=args.previous, max_expansions=args.max_expansions)
    print(json.dumps({"revision": revision["sha256"], "status": revision["status"],
                      "reused_stages": revision["certificate"]["reused_stages"],
                      "new_expansions": revision["certificate"]["new_expansions"],
                      "selection": revision["selection"]}, indent=2))
    return 0 if revision["status"] == "closed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
