"""Bounded two-stage inference through the existing Action/Observation runtime.

This module performs no network/model work until an authorized action callback
is invoked. A cascade returns an accepted small-stage answer immediately; an
abstention may escalate to a stronger action. Both stages reuse selective_policy
accounting, and the outer reservation protects their combined budget.

Task adapters define answer validity/equivalence and the cost unit. A budget
guarantee is conditional on honest action bounds, not a correctness guarantee.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json

import selective_policy as S


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class HybridPolicy:
    policy_id: str
    mode: str
    budget: int
    small: S.Policy | None = None
    reserve_fallback: bool = True
    cost_unit: str = "generated_tokens"

    def __post_init__(self):
        if not isinstance(self.policy_id, str) or not self.policy_id:
            raise ValueError("stable hybrid policy ID required")
        if self.mode not in ("small_only", "cascade", "strong_only", "abstain"):
            raise ValueError("undeclared hybrid mode")
        if type(self.budget) is not int or self.budget < 0 or type(self.reserve_fallback) is not bool:
            raise ValueError("nonnegative integer budget and Boolean reservation mode required")
        if not isinstance(self.cost_unit, str) or not self.cost_unit:
            raise ValueError("explicit common cost unit required")
        if self.mode in ("small_only", "cascade"):
            if not isinstance(self.small, S.Policy) or self.small.cost_unit != self.cost_unit:
                raise ValueError("small stage must use the common declared cost unit")
        elif self.small is not None:
            raise ValueError("unused small-stage policy is not allowed")


def family(strong_bound=8192):
    if type(strong_bound) is not int or strong_bound <= 0:
        raise ValueError("positive strong-action bound required")
    result = [HybridPolicy("abstain", "abstain", 0),
              HybridPolicy("strong_only", "strong_only", strong_bound)]
    for small in S.predeclared_family():
        result.extend((HybridPolicy("small_only:" + small.policy_id, "small_only", small.budget, small),
                       HybridPolicy("cascade:" + small.policy_id, "cascade", small.budget + strong_bound, small)))
    return result


def decide(small_actions, strong_action, policy):
    """Solve from lazy callbacks without receiving any reference answer.

    With reserve_fallback=True, reserve the stronger action's entire bound before
    allocating a small-stage budget. Unused reservations are not consumption.
    With False, small work may use the envelope and the later fallback can be
    refused. Contract validation and evidence deduplication fail closed.
    """
    if not isinstance(policy, HybridPolicy):
        raise ValueError("invalid hybrid policy")
    strong_needed = policy.mode in ("cascade", "strong_only")
    if strong_needed and (not isinstance(strong_action, S.Action)
                          or not isinstance(strong_action.action_id, str) or not strong_action.action_id
                          or type(strong_action.worst_case_cost) is not int or strong_action.worst_case_cost <= 0
                          or not callable(strong_action.execute)):
        raise ValueError("strong stage requires a bounded lazy Action")
    strong_bound = strong_action.worst_case_cost if strong_needed else 0
    if strong_needed and policy.reserve_fallback and strong_bound > policy.budget:
        raise ValueError("budget cannot reserve the declared fallback before execution")
    stages, spent, answer, answer_key, origin = [], 0, None, None, None
    reason = "declared_abstention"
    if policy.mode in ("small_only", "cascade"):
        available = policy.budget - (strong_bound if policy.mode == "cascade" and policy.reserve_fallback else 0)
        small_policy = replace(policy.small, budget=min(policy.small.budget, available))
        first = S.decide(small_actions, small_policy)
        spent = first.consumed_cost
        stages.append({"stage": "small", "decision": asdict(first)})
        reason = "small_abstained"
        if first.status == "accepted":
            answer, answer_key, origin, reason = first.answer, first.answer_key, "small", "small_accepted"
    if strong_needed and origin is None:
        if strong_bound > policy.budget - spent:
            reason = "fallback_budget_guard"
        else:
            prior_actions = set(stages[0]["decision"]["action_ids"]) if stages else set()
            prior_evidence = set(stages[0]["decision"]["evidence_ids"]) if stages else set()
            if strong_action.action_id in prior_actions:
                raise ValueError("duplicate action identity across stages")
            strong_policy = S.Policy(policy.policy_id + ":strong", policy.budget - spent,
                                     max_actions=1, min_votes=1, min_share="1", min_margin=1,
                                     cost_unit=policy.cost_unit)
            second = S.decide([strong_action], strong_policy)
            if set(second.evidence_ids) & prior_evidence:
                raise ValueError("duplicate evidence across stages")
            spent += second.consumed_cost
            stages.append({"stage": "strong", "decision": asdict(second)})
            reason = "strong_abstained"
            if second.status == "accepted":
                answer, answer_key, origin, reason = second.answer, second.answer_key, "strong", "strong_accepted"
    if spent > policy.budget:
        raise AssertionError("shared runtime violated its combined budget")
    result = {"schema": "prlm.hybrid-decision.v1", "policy_id": policy.policy_id,
              "policy_sha256": digest(asdict(policy)), "answer": answer, "answer_key": answer_key,
              "status": "accepted" if origin else "abstained", "origin": origin, "reason": reason,
              "consumed_cost": spent, "budget": policy.budget, "cost_unit": policy.cost_unit,
              "small_consumed_cost": sum(s["decision"]["consumed_cost"] for s in stages if s["stage"] == "small"),
              "strong_consumed_cost": sum(s["decision"]["consumed_cost"] for s in stages if s["stage"] == "strong"),
              "stages": stages, "correctness_certified": False}
    result["sha256"] = digest(result)
    return result
