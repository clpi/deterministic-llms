# Executable reference: incremental facts and policy eligibility

This bounded executable specification makes important counterexamples in the
[live incremental architecture](../../LIVE-INCREMENTAL.md) reproducible before
production connectors, inference adapters, and an effect gateway are built.

[harness/live_incremental.py](../../harness/live_incremental.py) uses the Python
standard library and the existing `selective_policy` module. It invokes no
model or external service.

## Supported fragment

- At most 256 Boolean atoms and 4,096 positive grounded Horn rules per snapshot.
- Rule bodies are conjunctions; rules with the same head offer alternative
  support. An empty body is an unconditional grounded rule.
- Immutable snapshots with scope, consecutive revision, declared universe,
  roots and rules; undeclared atoms and duplicate identities are refused.
- Cold least-fixed-point evaluation and incremental repair from changed roots,
  universe membership, and old/new rule heads.
- Dependency propagation over both snapshots' incidence, grounded rederivation
  within the affected cone, and preservation of unaffected facts.
- One well-founded provenance witness per fact, snapshot-bound eligibility for
  one action, and ordinary checkpoint validation with a cold facts check.
- Publication eligibility for an already accepted selective-policy result.

The complete rule list participates in snapshot identity. A new deny rule
invalidates a prior permit even when its old positive inputs stay unchanged.
This is conservative whole-snapshot binding. It does not implement general
negation, absence queries, top-k/range watchers, expiry or policy residuals.

## Runnable example

Run this Python from the repository root:

```python
import sys
sys.path.insert(0, "harness")
from live_incremental import Engine, HardPolicy, Rule, Snapshot, simulated_commit

atoms = ("source_current", "summary_current", "publish_allowed", "publish_denied")
rules = (
    Rule("summarize", "summary_current", ("source_current",)),
    Rule("allow_publication", "publish_allowed", ("summary_current",)),
)
engine = Engine(Snapshot("example-task", 0, atoms, ("source_current",), rules))
policy = HardPolicy("publish-v1", 0, "publish", "publish_allowed", "publish_denied")
permit = engine.evaluate(policy, "publish")
assert permit.status == "allow"
assert engine.support("publish_allowed").roots == ("source_current",)

# The caller owns history; this fixture is not a durable journal.
receipt = engine.update(Snapshot("example-task", 1, atoms, (), rules))
assert "summary_current" not in engine.facts
assert "publish_allowed" not in engine.facts
assert engine.evaluate(policy, "publish").status == "unknown"

try:
    simulated_commit(engine, policy, permit, "publish")
except ValueError as error:
    assert str(error) == "commit: stale snapshot"
else:
    raise AssertionError("stale permit was accepted")

restored = Engine.from_record(engine.to_record())
assert restored.facts == engine.facts
```

No output is published. `simulated_commit` checks the supplied current fixture,
caller-supplied policy, action ID and eligibility. There is no transaction with
an external system.

## API

| API | Contract |
|---|---|
| `Rule(rule_id, head, body)` | Validated immutable positive rule with canonical body order. |
| `Snapshot(scope, revision, atoms, roots, rules)` | Complete validated finite input. |
| `cold(snapshot)` | Least fixed point of supplied roots and rules. |
| `Engine(snapshot)` | Build facts and grounded witnesses. |
| `Engine.update(snapshot)` | Same scope, next revision; return affected/retained sets, rule work, identities, facts. |
| `Engine.support(atom)` | Root/rule support for one well-founded derivation. |
| `HardPolicy(policy_id, revision, action_id, allow_atom, deny_atom)` | Eligibility for exactly one action, independent of learned scores. |
| `Engine.evaluate(policy, action_id)` | Explicit deny wins; explicit allow permits; missing allow is unknown. |
| `simulated_commit(engine, policy, eligibility, action_id)` | Refuse stale, tampered, wrong-action, denied or unknown eligibility. |
| `accept_selective(decision, engine, policy, eligibility, action_id)` | Check accepted status and current publication eligibility; return the original decision. |
| `Engine.to_record()` / `Engine.from_record(record)` | Checkpoint round trip through ordinary validation and cold facts checking. |

Full canonical snapshot and policy JSON are compared. SHA-256 is an inspection
fingerprint. A consistently rewritten checkpoint describes a different valid
input; there is no signature/authenticity mechanism. The caller must establish
current authority before real effects; a historical fixture can be restored.

Absent allow support is `unknown` in this positive evidence fragment. Unknown
and explicit deny both refuse simulated commit. A production language's
default-deny semantics need a completeness contract for its applicable slice.

### Witness choice is history-dependent

`support()` returns one valid witness, not all proofs or a canonical choice.
Retained facts can become available earlier during incremental rederivation
than in cold evaluation. Checkpoints preserve facts and inputs but reconstruct
witnesses; the exact `support()` result can change.

With `r0: u -> target`, `r1: x -> target`, `r9: root -> u`, first derive from
`root`, then add `x`. Repair may use retained `u` and support through `root`;
cold restoration can choose `x`. Facts and policy outcomes agree, and both
proofs are valid. The suite preserves this counterexample. A production
observer requiring identical explanations must persist and validate witnesses
or implement a canonical evidence projection.

## Verification

```sh
python harness/test_live_incremental.py -v
python harness/test_selective_policy.py -v
```

The suite covers 64 exhaustive one-atom state pairs, 10,240 exhaustive two-atom
single root/rule edits across 1,024 starting configurations, and 512 deterministic
three-atom bulk replacements: 10,816 transition cases. Targeted tests cover
cycles, alternate support, conjunction, rule replacement, unaffected work,
universe changes, invalid updates, checkpoints, new denies, stale policies,
wrong actions, witness differences and selective-decision status.

An independent oracle enumerates Boolean assignments, retains all closed
supersets of the roots, and intersects them. It calls neither fixed-point
implementation. Mutation controls expose self-supporting facts and stale
permits. `harness/check_python.py` already discovers this test script.

[VALIDATION.md](VALIDATION.md) records actual commands, outputs and source
hashes. Finite tests do not constitute an unbounded proof.

## Limits

The rule-work counter excludes other maintenance: computing differences and
reverse incidence scans the supplied rules; canonical serialization traverses
the snapshot. Zero rule evaluations does not mean constant-time update. No
speedup is claimed.

There is no durable journal, connector, source authentication, tenant security
boundary, authority service, training, ledger, concurrency, remote fence,
compensation, model pass or KV reuse. Immutable Python records are API values,
not a sandbox against hostile interpreter access.

`accept_selective` trusts the supplied `Decision` as an existing runtime result.
It does not revalidate votes, policy digest, answer correctness, or observation
freshness. It cannot retroactively guard callbacks already executed by
`selective_policy.decide`. Production adapters must bind observations to
current inputs, and external effects require an enforceable fence. The narrower
publication-only adapter scope is itself tested.
