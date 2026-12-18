"""Recount retained policy decisions and source-token costs using only stdlib."""
from collections import defaultdict
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
contract = json.loads((HERE / "CONTRACT.json").read_text())
report = json.loads((HERE / "REPORT.json").read_text())
selection = json.loads((HERE / "SELECTION.json").read_text())
source = HERE.parent / "math-primary-cpu" / "math-Qwen_Qwen3-1.7B-Base.jsonl.gz"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(source) == contract["source_archive_sha256"]
assert sha(HERE / "SELECTION.json") == report["selection_sha256"]
with gzip.open(source, "rt") as stream:
    rows = {row["index"]: row for row in map(json.loads, stream)}
policies = {p["policy_id"]: p for p in contract["policies"]}
observed, totals = set(), defaultdict(lambda: {"accepted": 0, "errors": 0, "total_cost": 0, "problems": 0})
with gzip.open(HERE / "decisions.jsonl.gz", "rt") as stream:
    for line in stream:
        record = json.loads(line)
        split, identity, d = record["split"], record["example_id"], record["decision"]
        name = d["policy_id"]
        assert (split, name, identity) not in observed
        observed.add((split, name, identity))
        assert identity in contract["split_ids"][split]
        policy = policies[name]
        assert d["policy_sha256"] == hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        index = int(identity.rsplit(":", 1)[1])
        prefix = contract["action_order"][:len(d["action_ids"])]
        assert d["action_ids"] == [f"{identity}:{side}:{sample}" for side, sample in prefix]
        assert d["action_ids"] == d["evidence_ids"]
        cost, answers = 0, []
        for side, sample in prefix:
            method = rows[index]["methods"][side + "-8"]
            path = method["paths"][sample]
            assert len(path) <= 512
            cost += next((i + 1 for i, token in enumerate(path) if token in (151643, 151645)), len(path))
            answers.append(method["answers"][sample])
        assert d["consumed_cost"] == cost <= policy["budget"]
        if d["status"] == "accepted":
            assert d["answer"] in answers and type(record["correct"]) is bool
            assert d["support"] >= policy["min_votes"] and d["margin"] >= policy["min_margin"]
            assert Fraction(d["support"], d["valid_observations"]) >= Fraction(policy["min_share"])
        else:
            assert d["status"] == "abstained" and d["answer"] is None and record["correct"] is None
            if d["reason"] == "budget_guard" and len(prefix) < 16:
                assert policy["budget"] - cost < 512
        total = totals[(split, name)]
        total["problems"] += 1
        total["total_cost"] += cost
        total["accepted"] += d["status"] == "accepted"
        total["errors"] += d["status"] == "accepted" and not record["correct"]
for (split, name), total in totals.items():
    target = selection["rows"][name] if split == "calibration" else report["evaluation_analysis_selection_prohibited"][name]
    assert total == {k: target[k] for k in total}
assert len(observed) == 18 * (125 + 125) and len(totals) == 36
events = json.loads((HERE / "EVENTS.json").read_text())
previous = "0" * 64
for event in events:
    body = {k: v for k, v in event.items() if k != "sha256"}
    assert body["previous"] == previous
    previous = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    assert event["sha256"] == previous
names = [e["event"] for e in events]
assert names.index("selection_frozen_before_evaluation") < names.index("evaluation_decisions_complete") < names.index("evaluation_scored")
assert selection["selected_policy_id"] == report["selected_policy_id"]
print(json.dumps({"decisions_recounted": len(observed), "policy_split_rows_recounted": len(totals),
                  "exact_prefixes_verified": True, "costs_recounted_from_raw_tokens": True,
                  "every_hard_token_cap_respected": True, "acceptance_thresholds_checked": True,
                  "summary_counts_recounted": True, "event_chain_verified": True,
                  "selection_frozen_before_evaluation": True, "math_judgments_independently_recomputed": False,
                  "selected_policy_id": selection["selected_policy_id"]}, indent=2))
