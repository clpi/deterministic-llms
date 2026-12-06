# Inference context, observation reuse and finite policy

This guide covers the inference-specific adapter retained from the GPU
continuation. The general reactive architecture remains
[REACTIVE-CONTEXT-POLICY.md](../REACTIVE-CONTEXT-POLICY.md). This adapter has its own
explicit dependency declarations and evidence store; it does not claim to admit
source events or derive permissions through the general runtime journal. A
production bridge must carry those identities and permissions explicitly.

The same bounded observation interface supports model inference, repeated
analysis and finite policy optimization. Context is a dependency graph; evidence
is a realized observation under that graph; a policy consumes an affordable lazy
prefix. Policy closure is computed by the existing exact Pareto engine and
checked before selection.

## One set of contracts

| Mechanism | Implementation | Role |
|---|---|---|
| Lazy bounded work | `selective_policy.Action` | Declares a maximum cost before execution |
| Completed evidence | `selective_policy.Observation` | Carries answer, identity, status and consumed cost |
| Context dependency graph | `live_context.Context` | Identifies exactly the declared inputs to a computation |
| Persistent realized evidence | `live_context.EvidenceStore` | Stores hash-bound observations atomically in SQLite |
| Incremental execution | `live_context.Runtime` | Reuses the shared Action contract without duplicating its scheduler |
| Small/strong composition | `hybrid_solver.decide` | Reserves fallback first and accounts for both stages |
| Finite policy closure | `pareto_policy.solve` | Computes exact nondominated vectors and retains tied configurations |
| Persistent policy revisions | `live_policy.Controller` | Reuses unchanged prefix stages, records edits, and supports explicit rollback |

## Context edits

```python
from live_context import Context, Node

old = Context(
    {'problem': '6*7', 'model': {'revision': 'pinned'}, 'display': 'compact'},
    {'answer': Node(('problem', 'model'), {'decoder': 'greedy'}),
     'report': Node(('answer', 'display'), {'renderer': 1})},
)
new = old.edit({'display': 'detailed'})
assert new.delta(old)['changed'] == ['display', 'report']
assert new.fingerprint('answer') == old.fingerprint('answer')
```

Each node digest includes its stable semantic ID, descriptor and dependency
digests. The graph rejects duplicate IDs, missing dependencies and cycles.
Changing a fact invalidates its transitive dependents. Independent facts do not
invalidate unrelated nodes. Returning to an earlier fact configuration recovers
the original fingerprints. Persistent contexts retain branch/parent history.

The caller must declare every input that can affect a computation. A model
revision, prompt template, tokenizer, seed, runtime option, adapter source, or
external service version is an input when it changes the result. The engine
cannot infer an undeclared dependency, establish equivalence between arbitrary
programs, or turn hash equality into a mathematical proof of the answer.

## Reuse a realized observation

```python
from live_context import Runtime
from selective_policy import Action, Observation, Policy, decide

runtime = Runtime('out/evidence.sqlite', old, cost_unit='generated_tokens')
action = runtime.action(
    'answer',
    Action('sample:7', 512,
           lambda: Observation('sample:7', '42', '42', 120)),
    invocation={'seed': 7},
)
decision = decide([action], Policy('one', 512, min_votes=1))
accounting = runtime.accounting()
```

The example callback is a synthetic adapter; a real adapter supplies its own
bounded model or analysis operation. It is invoked only after the shared policy
admits its worst-case cost. Cache lookup also occurs inside that admitted
callback, so unaffordable future observations are not inspected. Independent
processes share per-action locks; simultaneous identical requests produce one
realized observation and reuse it thereafter.

Cached observations retain their original logical cost. This deliberately
preserves cold/warm policy behavior, including stopping and budget guards. The
separate `new_consumed_cost` counter is zero for a hit and reports consumed work
for successful misses; ordinary failed execution consumes its full reservation
conservatively. `execution_contract_valid` becomes false if a contract violation
is observed, and the shared runtime propagates the exception. No cap or accepted
decision is returned for such a violation.

Once a valid observation has been obtained, its exact charge is retained before
cache or receipt persistence. An operational write failure preserves that
observation and charge and returns `persistence_complete=false` with the affected
durability records. Integrity failures still raise a contract violation while
retaining already consumed work in accounting. A storage failure therefore
cannot turn a completed model call into a zero-cost event.

Evidence IDs remain unchanged on reuse; the shared scheduler rejects duplicate
evidence within a decision. Cache keys also bind the dependency closure,
invocation, action ID, declared bound and explicit cost unit. A cached model
sample is a past draw, never a newly independent sample. Only
observation-producing actions belong in this adapter; it does not memoize side
effects such as payments or external writes.

Base observation fields must round-trip through finite JSON without type
changes. Tuples, integer-key dictionaries and dataclass answer objects are
rejected instead of silently becoming different warm-cache answers. Raw model
sidecars are retained in the receipt. Hash checks establish integrity relative to
the retained content addresses; they do not authenticate an untrusted producer.

## Live policy closure

`live_policy.Controller` uses the exact finite domain schema described in
`PARETO_POLICY.md`. Each group enumerates its complete options and nonnegative
integer metric vector. Composition must be an independent sum. Coupled or
nonadditive effects require a different domain and proof; they are rejected.

```python
from live_policy import Controller

controller = Controller('out/live-policy')
first = controller.update(domain, query)
second = controller.update(updated_domain, query,
                           previous=first['sha256'], max_expansions=10000)
```

The controller constructs one dependency prefix per group. The exact engine
reuses verified stages before the first changed group and recomputes the suffix.
Changing only budget/query bounds reuses the entire frontier and requires zero
new optimization expansions. Changing the measurement context invalidates all
prefix reuse. The independent certificate checker still checks every retained
stage; this implementation does not claim constant-time recertification.

If the expansion budget ends before closure, the result is `unresolved`, with
no current selection. A historical selected route remains inspectable under its
own revision; it cannot be returned as optimal for the changed domain. A later
call can resume the checked prefix. Explicitly selecting an old revision gives a
reversible rollback without deleting later evidence.

```sh
python harness/live_policy.py \
  --store out/live-policy \
  --domain out/value/math-primary-cpu-pareto/DOMAIN.json \
  --query query.json \
  --max-expansions 10000
```

A query supplies nonnegative linear upper bounds and a lexicographic ordering
of every minimized metric. For example, a three-metric domain can minimize
`errors`, then `generated_tokens`, then `abstentions` under a total token ceiling.
The controller validates the query even if optimization is incomplete.

Every revision stores its domain, dependency context, full certificate,
independent audit and selected route. Re-reading a revision rechecks all of them,
including guarantee scope. The `finite_domain_optimum_established` field concerns
the declared measured finite domain. It does not establish future prediction
accuracy, unseen-model dominance, global research novelty or universal Pareto
optimality.

## Why the parts compose

The inference cache preserves the evidence and cost semantics that policy replay
consumes. The policy optimizer uses explicit metric tables instead of silently
learning from hidden future observations. Its certificate identifies the exact
domain over which pruning is safe. A context edit therefore has a concrete
effect: reuse unchanged realized evidence, invalidate dependent measurements,
recompute affected policy suffixes, and publish a new independently checked
revision. This same pattern applies to bounded compiler-analysis passes and
other deterministic or seeded observation tasks when their dependencies and
cost contracts are supplied faithfully.

The retained controls cover transitive invalidation, rollback, concurrent reuse,
cost-unit changes, corruption including rehashed malformed receipts, JSON type
preservation, hidden-future isolation, overrun propagation, exact query reuse,
suffix recomputation, interrupted optimization, and explicit historical rollback.
