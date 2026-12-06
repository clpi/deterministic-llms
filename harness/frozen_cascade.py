"""Execute an audited frozen DEV route through the shared bounded runtime.

Loading audits the complete empirical artifact. Predictions use an immutable
in-memory snapshot; disk edits take effect only through explicit audited reload.
The certificate concerns the recorded finite DEV table, not new answer accuracy.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import adaptive_archive as A
import cascade_analysis as C
import hybrid_solver as H
import pareto_policy as P
import selective_policy as S


SCHEMA = "prlm.frozen-cascade-execution.v1"
REQUIRED = {"CONTRACT.json", "REPORT.json", "SELECTION.json", "DOMAIN.json",
            "CERTIFICATE.json", "GLOBAL_CERTIFICATE.json", "EVENTS.json",
            "judgments.jsonl", A.DESCRIPTOR}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class FrozenCascade:
    """One explicit, complete, feasible DEV selection; no automatic fallback."""
    def __init__(self, directory, query_id):
        require(query_id in C.QUERY_IDS, "choose one of the three predeclared cascade queries")
        self._directory = Path(directory).resolve()
        self._query_id = query_id
        manifest_path = self._directory / "MANIFEST.json"
        require(manifest_path.is_file() and not manifest_path.is_symlink(), "regular analysis manifest required")
        manifest = json.loads(manifest_path.read_bytes())
        outputs, sources = manifest.get("outputs"), manifest.get("source_hashes")
        require(isinstance(outputs, dict) and REQUIRED <= outputs.keys(), "complete output manifest required")
        require(all(isinstance(n, str) and Path(n).name == n and n not in (".", "..") and _sha(h)
                    for n, h in outputs.items()), "invalid artifact manifest path or digest")
        expected_sources = {"harness/" + Path(module.__file__).name for module in (C, H, P, C.M, S, A)}
        require(isinstance(sources, dict) and set(sources) == expected_sources
                and all(_sha(h) for h in sources.values()), "complete pinned analysis source inventory required")
        descriptor = A.load_descriptor(self._directory)
        require({p["name"] for p in descriptor["parts"]} <= outputs.keys(), "decision archive parts missing from manifest")
        self._bindings = {manifest_path: P.file_digest(manifest_path)}
        self._bindings.update({self._directory / n: h for n, h in outputs.items()})
        self._bindings.update({C.ROOT / n: h for n, h in sources.items()})
        self._bindings[C.ROOT / "tasks/HYBRID_CASCADE_CONTRACT.json"] = C.CONTRACT_SHA
        self._bindings[Path(__file__).resolve()] = P.file_digest(__file__)
        self.verify_current()
        audit = C.audit(self._directory)
        require(audit["verified"] and audit["analysis_complete"], "partial cascade search cannot supply an executable route")
        read = lambda name: json.loads((self._directory / name).read_bytes())
        selection, certificate, declared = (read(n) for n in ("SELECTION.json", "CERTIFICATE.json", "CONTRACT.json"))
        selected = selection["queries"][query_id]
        require(selected["choice"]["feasible"] and selected["choice"]["finite_domain_optimum_established"]
                and selected["route"], "selected query is infeasible; no executable route")
        family = {p.policy_id: p for p in H.family(C.STRONG_BOUND)}
        self._policies = {subject: family[name] for subject, name in selected["route"].items()}
        require(selected["per_question_budget_by_subject"] == {s: p.budget for s, p in self._policies.items()},
                "frozen route budget mismatch")
        self._identity = {"query_id": query_id, "selection_sha256": audit["selection_sha256"],
            "certificate_sha256": certificate["certificate_sha256"], "domain_sha256": certificate["domain_sha256"],
            "manifest_sha256": self._bindings[manifest_path], "bridge_source_sha256": P.file_digest(__file__),
            "designation": declared["designation"], "selected_from": selection["selected_from"],
            "per_question_budget_by_subject": {s: p.budget for s, p in self._policies.items()},
            "finite_DEV_optimum_only": True, "future_accuracy_guaranteed": False,
            "backend_protocol_equivalence_established": False, "disk_changes_require_explicit_reload": True}
        self.verify_current()  # Do not accept a mixed cut if files changed during the audit.

    @property
    def identity(self):
        return deepcopy(self._identity)

    def verify_current(self):
        """Explicitly recheck all loaded bytes; predictions do not read disk."""
        for path, expected in self._bindings.items():
            require(path.is_file() and not path.is_symlink() and P.file_digest(path) == expected,
                    "loaded cascade artifact or source changed: " + str(path))
        return True

    def reload(self):
        """Return a new fully audited snapshot; never mutate this loaded route."""
        return type(self)(self._directory, self._query_id)

    def policy_for(self, subject):
        require(isinstance(subject, str) and subject in self._policies,
                "unknown subject; the frozen route has no default")
        return self._policies[subject]

    def decide(self, subject, small_actions, strong_action):
        policy = self.policy_for(subject)
        if policy.mode in ("cascade", "strong_only"):
            require(isinstance(strong_action, S.Action) and type(strong_action.worst_case_cost) is int
                    and strong_action.worst_case_cost == C.STRONG_BOUND,
                    "frozen strong action requires the 8192-token reservation")
        def small():
            for action in small_actions:
                require(isinstance(action, S.Action) and type(action.worst_case_cost) is int
                        and action.worst_case_cost == C.M.MAX_GENERATED_TOKENS,
                        "frozen small action requires the 512-token reservation")
                yield action
        decision = H.decide(small(), strong_action, policy)
        receipt = {"schema": SCHEMA, "selection": self.identity, "subject": subject,
                   "policy": asdict(policy), "budget": policy.budget,
                   "cost_unit": policy.cost_unit, "decision": decision,
                   "correctness_certified": False}
        receipt["sha256"] = H.digest(receipt)
        return receipt
