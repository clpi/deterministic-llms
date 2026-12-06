"""Tracked adapters to existing PRLM semantics, without new decision engines.

Selective replay consumes completed, label-free observation records lazily.
Only observations actually executed by selective_policy.decide become reads.
Its ordered affordable prefix, vote identity, logical cost and error behavior
remain those of the existing runtime. This adapter makes no model/provider call,
creates no independent sample, and spends no new inference budget.
"""
from dataclasses import asdict

import incremental_runtime as R
import selective_policy as S


SELECTIVE_OP = "prlm.selective-replay"
SELECTIVE_VERSION = "1"
POLICY_FIELDS = frozenset(S.Policy.__dataclass_fields__)
OBSERVATION_FIELDS = frozenset(S.Observation.__dataclass_fields__)
ACTION_FIELDS = frozenset(("action_id", "worst_case_cost", "observation_key"))


def _record(value, required, optional=()):
    if type(value) is not dict or not set(required) <= set(value) <= set(required) | set(optional):
        raise R.ContractError("unexpected or missing adapter record fields")
    return value


def _id(value):
    if type(value) is not str or not value or len(value) > 4096:
        raise R.ContractError("nonempty semantic identifier required")
    return value


def decision_record(decision):
    """Exact JSON projection of an existing Decision; tuples become lists."""
    if type(decision) is not S.Decision:
        raise R.ContractError("selective Decision required")
    value = asdict(decision)
    value["action_ids"] = list(decision.action_ids)
    value["evidence_ids"] = list(decision.evidence_ids)
    return R.clone(value)


def selective_replay(reader, params):
    _record(params, ("policy", "actions"))
    policy_key, actions_key = _id(params["policy"]), _id(params["actions"])
    record = reader.get(policy_key, observe="evidence")
    _record(record, ("policy_id", "budget"), POLICY_FIELDS - {"policy_id", "budget"})
    policy = S.Policy(**record)
    manifest = reader.get(actions_key, observe="evidence")
    if type(manifest) is not list:
        raise R.ContractError("ordered action manifest list required")
    # Manifest schema admission examines declared metadata, never completed
    # observations. Label/judgment fields are not admitted as action metadata.
    for entry in manifest:
        _record(entry, ACTION_FIELDS)
        _id(entry["action_id"])
        _id(entry["observation_key"])
        if type(entry["worst_case_cost"]) is not int or entry["worst_case_cost"] <= 0:
            raise R.ContractError("positive declared action cost bound required")

    def actions():
        # Actions are requested lazily in the original order. Future observation
        # records are never read to discover their answers or actual costs.
        for entry in manifest:
            action_id = entry["action_id"]
            observation_key = entry["observation_key"]
            bound = entry["worst_case_cost"]
            def execute(key=observation_key):
                value = reader.get(key, observe="evidence")
                # Missing or malformed completed records raise inside execute:
                # the existing runner records its normal bounded action error.
                _record(value, OBSERVATION_FIELDS - {"status"}, ("status",))
                return S.Observation(**value)
            yield S.Action(action_id, bound, execute)

    return decision_record(S.decide(actions(), policy))


def register_selective_replay(registry):
    registry.register(SELECTIVE_OP, SELECTIVE_VERSION, selective_replay)
    return registry


def install(registry):
    """Install wrappers for both existing selective and positive-closure logic."""
    R.register_positive_closure(registry)
    return register_selective_replay(registry)
