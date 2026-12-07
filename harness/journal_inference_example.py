"""A deterministic observation, policy edit and restart on one shared Journal.

No model download, inference provider, network operation or paid work is used.
The callback is an ordinary bounded selective Action. Its original result is
then replayed after policy recertification without executing another callback.
"""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import incremental_journal as J
import incremental_runtime as R
import journal_inference as I
import journal_policy as P
import pareto_policy as E
import selective_policy as S


def registry():
    result = P.install(I.install(R.Registry()))
    result.register("example-policy-qualified", "1", lambda reader, params:
                    reader.get(params["policy"], observe="evidence").get("status") == "closed")
    return result


def run(directory):
    path = Path(directory) / "shared.sqlite"
    semantics = {"canonicalizer": {"name": "exact-decimal", "version": "1"},
                 "verifier": {"name": "arithmetic-control", "version": "1"}}
    domain = {"schema": E.SCHEMA, "composition": "independent_sum", "metrics": ["tokens", "errors"],
              "context": {"scope": "deterministic example"},
              "groups": [{"id": "one", "options": [{"id": "small", "values": [1, 1], "payload": {}},
                                                         {"id": "strong", "values": [4, 0], "payload": {}}]}]}
    query = {"upper_bounds": [], "lexicographic_minimize": ["errors", "tokens"]}
    reg = registry()
    journal = J.Journal(path, reg)
    journal.create("live", "genesis", R.Runtime({"problem": "6*7", "model": {"name": "deterministic-control"},
        "allow": True, "interpretation": semantics, "domain": domain, "query": query,
        "voting": asdict(S.Policy("one", 4, min_votes=1, cost_unit="tokens"))}, {}, reg, scope="live"))
    policy = P.Controller(journal, "live")
    first = policy.update("policy-initial", "route", domain_key="domain", query_key="query", guards=["allow"])
    journal.commit("live", "qualification", expected_head=journal.head("live").event_id,
                   definitions={"qualified": R.Definition("example-policy-qualified", "1", {"policy": policy.key("current", "route")})})
    bridge = I.Bridge(journal, "live")
    bridge.actuator.configure("resources", {"tokens": 10})
    bridge.configure("binding", "answer", {"facts": {"problem": "problem", "model": "model"},
        "nodes": {"answer": {"dependencies": ["problem", "model"], "descriptor": {"adapter": "arithmetic-control-v1"}}},
        "target": "answer", "action_id": "solve", "worst_case_cost": 4, "cost_unit": "tokens",
        "invocation": {"seed": 0}, "interpretation_key": "interpretation", "interpretation": semantics,
        "guards": ["allow", "qualified"]})
    selection = bridge.selective("selective-view", "answer", policy_key="voting", slots=["answer"], guards=["allow", "qualified"])
    bridge.prepare("prepare", "attempt", "answer")
    claim = bridge.claim("claim", "attempt", worker="local-example")
    callback_count = 0
    def execute():
        nonlocal callback_count
        callback_count += 1
        return S.Observation("original-example-observation", "42", "42", 2)
    action = S.Action("solve", 4, execute)
    observed = action.execute()
    bridge.settle("settle", "attempt", worker="local-example", fence=claim["fence"], status="completed",
                  observation=asdict(observed), actual_cost=observed.consumed_cost)
    before = journal.checkout("live").demand(selection["node"]).value
    bridge.publish("first-publication", selection["node"])

    changed_query = {"upper_bounds": [], "lexicographic_minimize": ["tokens", "errors"]}
    journal.commit("live", "query-edit", expected_head=journal.head("live").event_id, updates={"query": changed_query})
    stale = bridge.current("answer").value
    second = policy.update("policy-recertified", "route", domain_key="domain", query_key="query", guards=["allow"], previous=first["sha256"])
    restarted = J.Journal(path, registry())
    resumed = I.Bridge(restarted, "live")
    after = restarted.checkout("live").demand(selection["node"]).value
    resumed.publish("replay-publication", selection["node"])
    result = {"schema": "prlm.journal-inference-example.v1", "callback_calls": callback_count,
              "first_decision": before, "stale_policy_withdraws_observation": stale["status"] != "current",
              "replayed_decision": after, "logical_decisions_equal": before["decision"] == after["decision"],
              "policy_revision_preserved": policy.read_revision(first["sha256"])["sha256"] == first["sha256"],
              "policy_query_new_expansions": second["certificate"]["new_expansions"],
              "resources": resumed.actuator.status()["resources"], "journal_audit": restarted.audit_storage()}
    assert result["logical_decisions_equal"] and result["stale_policy_withdraws_observation"]
    assert result["resources"]["tokens"]["spent"] == 2 and result["callback_calls"] == 1
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="prlm-shared-journal-", dir="/tmp") as directory:
        print(json.dumps(run(directory), sort_keys=True, indent=2))
