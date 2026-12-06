"""Task-independent, bounded selective decisions from a lazy evidence prefix.

Runtime sees only action contracts and their completed observations. Labels are
accepted solely by the separate calibration/reporting interface. Answer keys
must be supplied by a task adapter without consulting gold answers. Numerical
binomial bounds have their usual fixed-policy IID assumptions; this campaign's
benchmark replay remains exploratory.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math


class ContractViolation(ValueError):
    """A backend contradicted its bound; callers must not certify a cost cap."""


@dataclass(frozen=True)
class Observation:
    evidence_id: str
    answer_key: str | None
    answer: object
    consumed_cost: int
    status: str = "ok"


@dataclass(frozen=True)
class Action:
    action_id: str
    worst_case_cost: int
    execute: object                         # zero-argument callable; deliberately no labels


@dataclass(frozen=True)
class Policy:
    policy_id: str
    budget: int
    max_actions: int = 8
    min_votes: int = 2
    min_share: str = "2/3"
    min_margin: int = 1
    cost_unit: str = "generated_tokens"

    def __post_init__(self):
        if not isinstance(self.policy_id, str) or not self.policy_id or not isinstance(self.cost_unit, str) or not self.cost_unit:
            raise ValueError("stable policy ID and cost unit required")
        for name in ("budget", "max_actions", "min_votes", "min_margin"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid {name}")
        if (self.max_actions == 0 or self.min_votes == 0 or not isinstance(self.min_share, str)
                or not 0 <= Fraction(self.min_share) <= 1):
            raise ValueError("invalid acceptance threshold")


@dataclass(frozen=True)
class Decision:
    answer: object
    answer_key: str | None
    status: str
    reason: str
    consumed_cost: int
    evidence_ids: tuple
    action_ids: tuple
    support: int
    valid_observations: int
    margin: int
    policy_id: str
    policy_sha256: str
    cost_unit: str


def policy_digest(policy):
    return hashlib.sha256(json.dumps(asdict(policy), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def predeclared_family():
    """The 18 exploratory policies declared in SELECTIVE_POLICY_CONTRACT.json."""
    return [Policy(f"b{budget}-v{votes}-s{share.replace('/', '_')}", budget,
                   max_actions=16, min_votes=votes, min_share=share, min_margin=1)
            for budget in (1024, 2048, 4096) for votes in (2, 3, 4) for share in ("2/3", "1")]


def validate_observation(observation, bound):
    if (not isinstance(observation, Observation) or not isinstance(observation.evidence_id, str)
            or not observation.evidence_id or observation.status not in ("ok", "invalid", "error")
            or type(observation.consumed_cost) is not int
            or not 0 <= observation.consumed_cost <= bound
            or (observation.answer_key is not None and not isinstance(observation.answer_key, str))):
        raise ContractViolation("observation violates its action contract; cost cap cannot be certified")


def decide(actions, policy):
    """Execute only an affordable prefix; terminate when its threshold accepts.

    A refused next action is never executed, inspected for actual cost, skipped,
    or replaced by a cheaper future action. On execution failure its entire
    reserved worst-case cost is charged. Successful actions must report a cost
    within their declared bound; a violation aborts instead of claiming a cap.
    """
    stream = iter(actions)
    spent, votes, answers, evidence, action_ids = 0, {}, {}, [], []
    leader, support, valid, margin, reason = None, 0, 0, 0, "actions_exhausted"
    for _ in range(policy.max_actions):
        if spent >= policy.budget:
            reason = "budget_guard"
            break
        try:
            action = next(stream)
        except StopIteration:
            break
        if (not isinstance(action, Action) or not isinstance(action.action_id, str) or not action.action_id
                or type(action.worst_case_cost) is not int or action.worst_case_cost <= 0
                or not callable(action.execute)):
            raise ValueError("invalid action contract")
        if action.action_id in action_ids:
            raise ValueError("duplicate action ID")
        if action.worst_case_cost > policy.budget - spent:
            reason = "budget_guard"
            break
        try:
            observation = action.execute()
        except ContractViolation:
            raise
        except Exception:
            observation = Observation("error:" + action.action_id, None, None, action.worst_case_cost, "error")
        validate_observation(observation, action.worst_case_cost)
        if observation.evidence_id in evidence:
            raise ValueError("duplicate evidence cannot earn another vote")
        spent += observation.consumed_cost
        action_ids.append(action.action_id)
        evidence.append(observation.evidence_id)
        if observation.status == "ok" and observation.answer_key is not None:
            key = observation.answer_key
            votes[key] = votes.get(key, 0) + 1
            answers.setdefault(key, observation.answer)
            valid += 1
            # Dict insertion order makes ties resolve to the earliest observed key.
            leader = max(votes, key=votes.get)
            support = votes[leader]
            margin = support - max((n for k, n in votes.items() if k != leader), default=0)
            if (support >= policy.min_votes and margin >= policy.min_margin
                    and Fraction(support, valid) >= Fraction(policy.min_share)):
                return Decision(answers[leader], leader, "accepted", "threshold", spent,
                                tuple(evidence), tuple(action_ids), support, valid, margin,
                                policy.policy_id, policy_digest(policy), policy.cost_unit)
    else:
        reason = "action_limit"
    return Decision(None, None, "abstained", reason, spent, tuple(evidence), tuple(action_ids),
                    support, valid, margin, policy.policy_id, policy_digest(policy), policy.cost_unit)


def replay_actions(records, worst_case_cost, evidence_prefix="replay"):
    """Lazy adapter for cached traces: records[i] is read only when action i runs.

    Records contain answer_key, answer, consumed_cost, and optional status.
    ``worst_case_cost`` comes from a preregistered generation limit, never from
    the completed trace's length. A task adapter handles answer equivalence.
    """
    for index in range(len(records)):
        action_id = f"{evidence_prefix}:{index}"
        def execute(i=index, evidence_id=action_id):
            r = records[i]
            return Observation(evidence_id, r["answer_key"], r.get("answer"),
                               r["consumed_cost"], r.get("status", "ok"))
        yield Action(action_id, worst_case_cost, execute)


def population_digest(ids):
    ids = list(ids)
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("unique nonempty string example IDs required")
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def family_digest(policies):
    policies = list(policies)
    if not policies or len({p.policy_id for p in policies}) != len(policies):
        raise ValueError("finite nonempty family with unique policy IDs required")
    if len({p.cost_unit for p in policies}) != 1:
        raise ValueError("cannot compare policies measured in different cost units")
    text = json.dumps([asdict(p) for p in sorted(policies, key=lambda p: p.policy_id)],
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def report(decisions, correctness):
    """Post-decision scoring. Correctness is supplied by a separate task judge.

    No rejected answer is assigned zero risk: with zero acceptances, conditional
    risk is undefined (None). Costs include work spent on rejected examples.
    """
    digest = population_digest(decisions)
    if not decisions or set(correctness) != set(decisions):
        raise ValueError("scoring requires exactly the decision population")
    if len({d.cost_unit for d in decisions.values()}) != 1:
        raise ValueError("mixed cost units")
    if len({(d.policy_id, d.policy_sha256) for d in decisions.values()}) != 1:
        raise ValueError("mixed policy contracts")
    accepted = errors = cost = 0
    reasons = {}
    for example_id, decision in decisions.items():
        if decision.status not in ("accepted", "abstained"):
            raise ValueError("unknown decision status")
        if type(decision.consumed_cost) is not int or decision.consumed_cost < 0:
            raise ValueError("invalid decision cost")
        correct = correctness[example_id]
        if decision.status == "accepted":
            if type(correct) is not bool:
                raise ValueError("accepted decisions require a Boolean correctness observation")
            accepted += 1
            errors += not correct
        elif correct is not None:
            raise ValueError("abstentions have no judged answer")
        cost += decision.consumed_cost
        reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
    n = len(decisions)
    first = next(iter(decisions.values()))
    return {"population_sha256": digest, "policy_id": first.policy_id,
            "policy_sha256": first.policy_sha256, "problems": n, "accepted": accepted,
            "errors": errors, "coverage": accepted / n,
            "conditional_risk": errors / accepted if accepted else None,
            "correct_overall": (accepted - errors) / n, "total_cost": cost,
            "mean_cost": cost / n, "cost_unit": first.cost_unit,
            "reasons": reasons}


def binomial_upper(errors, accepted, delta):
    """Exact one-sided binomial inversion (Clopper-Pearson), numerically solved.

    The returned upper endpoint is conservatively rounded; no normal/Wald
    approximation. This bounds conditional error for a fixed acceptance rule
    on IID calibration examples, not arbitrary dependent benchmark rows.
    """
    if (type(errors) is not int or type(accepted) is not int or not 0 <= errors <= accepted
            or not isinstance(delta, (float, int)) or isinstance(delta, bool) or not 0 < delta < 1):
        raise ValueError("invalid binomial observation or failure probability")
    if accepted == 0 or errors == accepted:
        return 1.0
    if errors == 0:
        return min(1.0, math.nextafter(-math.expm1(math.log(delta) / accepted), 1.0))
    logs = [math.lgamma(accepted + 1) - math.lgamma(i + 1) - math.lgamma(accepted - i + 1)
            for i in range(errors + 1)]
    target = math.log(delta)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        p = (lo + hi) / 2
        if p <= lo or p >= hi:
            break
        values = [v + i * math.log(p) + (accepted - i) * math.log1p(-p) for i, v in enumerate(logs)]
        peak = max(values)
        log_cdf = peak + math.log(math.fsum(math.exp(v - peak) for v in values))
        if log_cdf > target:
            lo = p
        else:
            hi = p
    return min(1.0, math.nextafter(hi + 1e-12, 1.0))


def calibrate(policies, decisions, correctness, *, evaluation_ids, training_ids=(),
              risk_limit=0.1, delta=0.05):
    """Choose maximum calibration coverage subject to a simultaneous risk bound.

    The complete family must be fixed before calibration labels are inspected.
    Fit any generators/key adapters on training IDs only. Evaluation IDs are
    explicitly disjoint and are never scored/read here. Selection is frozen by
    policy ID plus the family and population digests. This does not attest IID,
    independent training, faithful costs, or future non-regression.
    """
    policies = list(policies)
    family = family_digest(policies)
    ids = {p.policy_id for p in policies}
    if set(decisions) != ids or set(correctness) != ids:
        raise ValueError("calibration must include the entire predeclared family")
    if not math.isfinite(risk_limit) or not 0 <= risk_limit <= 1 or not 0 < delta < 1:
        raise ValueError("invalid risk/failure limits")
    population = set(decisions[policies[0].policy_id])
    if not population or any(set(d) != population for d in decisions.values()):
        raise ValueError("policy calibration populations differ")
    evaluation_ids, training_ids = list(evaluation_ids), list(training_ids)
    population_digest(evaluation_ids)
    population_digest(training_ids)
    if population & set(evaluation_ids) or population & set(training_ids) or set(evaluation_ids) & set(training_ids):
        raise ValueError("training, calibration, and evaluation IDs must be disjoint")
    table = {}
    for policy in policies:
        for d in decisions[policy.policy_id].values():
            if (d.policy_id != policy.policy_id or d.policy_sha256 != policy_digest(policy)
                    or d.cost_unit != policy.cost_unit or d.consumed_cost > policy.budget):
                raise ValueError("decision does not match its policy contract")
        row = report(decisions[policy.policy_id], correctness[policy.policy_id])
        row["conditional_risk_upper"] = binomial_upper(row["errors"], row["accepted"], delta / len(policies))
        row["feasible"] = row["accepted"] > 0 and row["conditional_risk_upper"] <= risk_limit
        table[policy.policy_id] = row
    feasible = [name for name, row in table.items() if row["feasible"]]
    chosen = min(feasible, key=lambda name: (-table[name]["accepted"], table[name]["errors"],
                                           table[name]["total_cost"], name)) if feasible else None
    return {"selected_policy_id": chosen, "family_sha256": family,
            "calibration_population_sha256": population_digest(population),
            "evaluation_population_sha256": population_digest(evaluation_ids),
            "training_population_sha256": population_digest(training_ids),
            "risk_limit": risk_limit, "family_failure_probability": delta,
            "bound": "one-sided exact binomial inversion, Bonferroni over the complete finite family",
            "assumptions": ["Policies fixed independently of calibration labels", "IID calibration examples",
                            "Task comparator and action cost bounds are faithful", "No evaluation labels used for selection"],
            "campaign_status": "exploratory", "future_risk_guarantee_established": False,
            "no_regression_claim": False, "rows": table}
