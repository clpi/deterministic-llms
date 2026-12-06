"""Reconstructed bounded adaptive runtime for the previously frozen12-policy family.

The original source checkout was lost in a workspace reset. The original
12,000 decision records survived byte-for-byte; this source is a transparent
reconstruction, not a replacement claim for their historical source hashes.
The runtime receives lazy Actions and completed observations, never gold labels.
"""
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path

import selective_policy as S


ROOT = Path(__file__).resolve().parent.parent
CONTRACT_SHA256 = "323e6d33e9b4cf1bab0ed722e7331e6ecfbcc53513a7c1eea907286e8a6d4b1b"
HISTORICAL_FIT_SHA256 = "084d7914f655d32c6fc0bd60b9b56787c7caefb6ad6d20eab58eabd9250b0661"
FEATURES = ("mean", "bottom10", "tail", "selfcert", "mean_lp", "cert_share", "argmax_rate", "tokens_over_512")
CHANNELS = ("cot", "pal")
BOUND = 512
VOTE_BOUND = 2.0


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def frozen_contract():
    path = ROOT / "tasks/ADAPTIVE_MATH_CONTRACT.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTRACT_SHA256:
        raise ValueError("frozen adaptive family contract changed")
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Policy:
    policy_id: str
    budget: int
    route: str
    aggregator: str
    max_actions: int = 16

    def __post_init__(self):
        if (not isinstance(self.policy_id, str) or not self.policy_id or type(self.budget) is not int
                or self.budget < 0 or type(self.max_actions) is not int or not 1 <= self.max_actions <= 16
                or self.route not in ("interleave", "information", "cot_only", "pal_only")
                or self.aggregator not in ("confidence", "signed")):
            raise ValueError("invalid bounded adaptive policy")


def family():
    return [Policy(f"b{budget}-{route}-{aggregator}", budget, route, aggregator)
            for budget in (1024, 2048, 4096) for route in ("interleave", "information")
            for aggregator in ("confidence", "signed")]


def controls():
    return [Policy(f"control-b{budget}-{channel}-only-{aggregator}", budget, channel + "_only", aggregator)
            for budget in (1024, 2048, 4096) for channel in CHANNELS for aggregator in ("confidence", "signed")]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def features(confidence, cost):
    confidence = confidence or {}
    result = {name: float(confidence[name]) if finite(confidence.get(name)) else None for name in FEATURES[:-1]}
    if type(cost) is not int or not 0 <= cost <= BOUND:
        raise ValueError("invalid observed token cost")
    result["tokens_over_512"] = cost / BOUND
    return result


def transform(values, model):
    normalized, missing = [], []
    for name, mean, deviation in zip(FEATURES, model["means"], model["deviations"]):
        value = values.get(name)
        present = finite(value)
        normalized.append(max(-5.0, min(5.0, (float(value) - mean) / deviation)) if present else 0.0)
        missing.append(0.0 if present else 1.0)
    return [1.0] + normalized + missing


def fit_channel(examples):
    """DEV-only full-batch logistic fit; examples are (features, boolean label)."""
    if any(type(label) is not bool for _, label in examples):
        raise ValueError("binary training labels required")
    count, correct = len(examples), sum(label for _, label in examples)
    prior = (correct + 1) / (count + 2)
    means, deviations = [], []
    for name in FEATURES:
        observed = [float(values[name]) for values, _ in examples if finite(values.get(name))]
        mean = sum(observed) / len(observed) if observed else 0.0
        sd = math.sqrt(sum((x - mean) ** 2 for x in observed) / len(observed)) if observed else 1.0
        means.append(mean)
        deviations.append(max(sd, 0.000001))
    model = {"version": "channel-logistic-gd-v1", "count": count, "correct": correct,
             "prior": prior, "means": means, "deviations": deviations,
             "coefficients": [math.log(prior / (1 - prior))] + [0.0] * (2 * len(FEATURES)),
             "fallback": "empty" if count == 0 else "constant_class" if correct in (0, count) else None}
    if model["fallback"] is None:
        matrix = [(transform(values, model), float(label)) for values, label in examples]
        beta = model["coefficients"]
        for _ in range(250):
            gradient = [0.0] * len(beta)
            for vector, label in matrix:
                z = sum(w * x for w, x in zip(beta, vector))
                probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
                error = probability - label
                for j, x in enumerate(vector):
                    gradient[j] += error * x
            beta = [w - 0.05 * (gradient[j] / count + (0.01 * w if j else 0.0)) for j, w in enumerate(beta)]
        model["coefficients"] = beta
    positive = [values["mean"] for values, _ in examples if finite(values.get("mean"))]
    scale = sum(positive) / len(positive) if positive else 1.0
    model["confidence_scale"] = scale if scale > 0 else 1.0
    return model


def fit_dev(rows):
    """Only even-index references enter fitting; no evaluation label is read."""
    import selective_math as M
    dev = [r for r in rows if r["index"] % 2 == 0]
    if [r["index"] for r in dev] != list(range(0, 500, 2)):
        raise ValueError("fit requires the exact original even250 population")
    judge = M.MathJudge({M.example_id(r["index"]): r["gold"] for r in dev})
    examples = {channel: [] for channel in CHANNELS}
    for row in dev:
        for channel in CHANNELS:
            method = row["methods"][channel + "-8"]
            for index, answer in enumerate(method["answers"]):
                if answer is None:
                    continue
                values = features(row["conf"][channel + "-8"][index], M.token_cost(method["paths"][index]))
                examples[channel].append((values, bool(judge.correct(M.example_id(row["index"]), answer))))
    result = {"schema": "prlm.adaptive-fit.reconstruction.v1", "contract_sha256": CONTRACT_SHA256,
              "features": list(FEATURES), "training_ids": [M.example_id(r["index"]) for r in dev],
              "channels": {channel: fit_channel(examples[channel]) for channel in CHANNELS},
              "historical_calibration_sha256": HISTORICAL_FIT_SHA256,
              "historical_file_bytes_recovered": False, "probability_calibration_guarantee": False}
    result["sha256"] = digest(result)
    return result


def weight(values, channel, aggregator, calibration):
    model = calibration["channels"][channel]
    if aggregator == "confidence":
        confidence = values.get("mean")
        if not finite(confidence) or confidence <= 0:
            return 0.25
        return max(0.25, min(VOTE_BOUND, confidence / model["confidence_scale"]))
    z = sum(w * x for w, x in zip(model["coefficients"], transform(values, model)))
    return max(-VOTE_BOUND, min(VOTE_BOUND, z))


@dataclass(frozen=True)
class Observation(S.Observation):
    features: dict = field(default_factory=dict)


def allowed(policy):
    return (policy.route.split("_")[0],) if policy.route.endswith("_only") else CHANNELS


def winner(scores):
    key = max(scores, key=scores.get) if scores else None
    return key if key is not None and scores[key] > 0 else None


def winner_certificate(scores, remaining):
    leader = winner(scores)
    if leader is None:
        return None
    largest_rival = max([0.0] + [score for key, score in scores.items() if key != leader])
    margin = scores[leader] - largest_rival
    bound = VOTE_BOUND * remaining
    guard = 1e-12 * max(1.0, abs(scores[leader]), abs(largest_rival), abs(bound))
    if margin <= bound + guard:
        return None
    return {"leader_key": leader, "leader_score": scores[leader], "largest_rival_or_unseen": largest_rival,
            "margin": margin, "remaining_observations": remaining, "per_vote_absolute_bound": VOTE_BOUND,
            "adversarial_margin_reduction_bound": bound, "numerical_guard": guard,
            "winner_invariant": True, "correctness_certified": False}


def terminal(policy, counts, spent, scores, capacities):
    count = sum(counts.values())
    if count >= policy.max_actions:
        return "action_limit", None
    remaining = min(policy.max_actions - count, sum(capacities[c] - counts[c] for c in allowed(policy)))
    if remaining == 0:
        return "actions_exhausted", None
    if spent + BOUND > policy.budget:
        return "budget_guard", None
    certificate = winner_certificate(scores, remaining)
    return ("winner_invariant", certificate) if certificate is not None else (None, None)


def choose_channel(policy, counts, costs, votes, scores, capacities):
    available = [c for c in allowed(policy) if counts[c] < capacities[c]]
    if not available:
        raise ValueError("no remaining channel")
    if policy.route != "information":
        return min(available, key=lambda c: (counts[c], CHANNELS.index(c)))
    for channel in CHANNELS:
        if channel in available and counts[channel] == 0:
            return channel
    leader = winner(scores)
    utilities = {}
    for channel in available:
        valid = sum(votes[channel].values())
        probability_valid = (valid + 1) / (counts[channel] + 2)
        leader_probability = (votes[channel][leader] + 1) / (valid + len(scores) + 1)
        novelty = 1 / (1 + valid)
        exploration = math.sqrt(math.log(2 + sum(counts.values())) / (1 + counts[channel]))
        expected_cost = (costs[channel] + BOUND) / (counts[channel] + 1)
        utilities[channel] = probability_valid * (1 - leader_probability + novelty + exploration) / expected_cost
    return max(available, key=lambda c: utilities[c])


def decide(actions, policy, calibration):
    """Admit fixed512-token callbacks from one observed prefix at a time."""
    if calibration.get("sha256") != digest({k: v for k, v in calibration.items() if k != "sha256"}):
        raise ValueError("calibration content does not match its declared identity")
    if set(actions) != set(CHANNELS) or any(len(actions[c]) > 8 for c in CHANNELS):
        raise ValueError("at most eight action contracts per declared channel required")
    capacities = {c: len(actions[c]) for c in CHANNELS}
    ids = [a.action_id for c in CHANNELS for a in actions[c]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate action identity")
    if any(not isinstance(a, S.Action) or a.worst_case_cost != BOUND or not callable(a.execute)
           for c in CHANNELS for a in actions[c]):
        raise ValueError("each callback must declare the frozen512-token bound")
    counts, costs = {c: 0 for c in CHANNELS}, {c: 0 for c in CHANNELS}
    votes, scores, representatives, events, evidence_ids = {c: Counter() for c in CHANNELS}, {}, {}, [], set()
    spent = 0
    while True:
        reason, certificate = terminal(policy, counts, spent, scores, capacities)
        if reason is not None:
            break
        channel = choose_channel(policy, counts, costs, votes, scores, capacities)
        action = actions[channel][counts[channel]]
        reservation = spent + BOUND
        try:
            observation = action.execute()
            if (not isinstance(observation, Observation) or type(observation.consumed_cost) is not int
                    or not 0 <= observation.consumed_cost <= BOUND or not isinstance(observation.evidence_id, str)
                    or not observation.evidence_id or observation.evidence_id in evidence_ids
                    or (observation.answer_key is not None and (not isinstance(observation.answer_key, str)
                        or not observation.answer_key or observation.answer is None))
                    or set(observation.features) != set(FEATURES)
                    or any(v is not None and not finite(v) for v in observation.features.values())):
                raise ValueError("invalid or duplicate completed observation")
            evidence_ids.add(observation.evidence_id)
        except Exception as exc:
            observation = Observation(action.action_id, None, None, BOUND, "error", {name: None for name in FEATURES})
        vote = weight(observation.features, channel, policy.aggregator, calibration) if observation.answer_key is not None else 0.0
        counts[channel] += 1
        costs[channel] += observation.consumed_cost
        spent += observation.consumed_cost
        if observation.answer_key is not None:
            key = observation.answer_key
            scores[key] = scores.get(key, 0.0) + vote
            representatives.setdefault(key, observation.answer)
            votes[channel][key] += 1
        event = {"sequence": len(events), "channel": channel, "action_id": action.action_id,
                 "evidence_id": observation.evidence_id, "answer": observation.answer,
                 "answer_key": observation.answer_key, "features": observation.features,
                 "status": observation.status, "consumed_cost": observation.consumed_cost,
                 "reserved_total_before_callback": reservation, "cumulative_cost": spent, "vote": vote,
                 "previous_sha256": events[-1]["sha256"] if events else None}
        event["sha256"] = digest(event)
        events.append(event)
    key = winner(scores)
    result = {"policy_id": policy.policy_id, "policy_sha256": digest(asdict(policy)),
              "calibration_sha256": calibration["sha256"],
              "contract_sha256": CONTRACT_SHA256, "status": "accepted" if key is not None else "abstained",
              "answer": representatives[key] if key is not None else None, "answer_key": key,
              "reason": reason, "consumed_cost": spent, "action_count": len(events),
              "channel_counts": counts, "scores": scores, "certificate": certificate,
              "events": events, "last_event_sha256": events[-1]["sha256"] if events else None,
              "cost_unit": "generated_solution_tokens"}
    result["sha256"] = digest(result)
    return result


def replay_actions(methods, confidence, identity, comparison=None):
    """No future answer, feature, or cost is read before its callback executes."""
    import selective_math as M
    keys = M.IncrementalKeys(comparison)
    result = {c: [] for c in CHANNELS}
    for channel in CHANNELS:
        for sample in range(8):
            action_id = f"{identity}:{channel}:{sample}"
            def execute(channel=channel, sample=sample, action_id=action_id):
                method = methods[channel + "-8"]
                answer = method["answers"][sample]
                cost = M.token_cost(method["paths"][sample])
                values = features(confidence[channel + "-8"][sample], cost)
                key = keys.observe(answer)
                return Observation(action_id, key, answer, cost, "ok" if key is not None else "invalid", values)
            result[channel].append(S.Action(action_id, BOUND, execute))
    return result
