# Budgeted evidence policies

PRLM now has a reusable decision layer that consumes an ordered stream of
evidence, returns an answer or an explicit abstention, and accounts for an
explicit resource unit. The implementation is
[`harness/selective_policy.py`](harness/selective_policy.py). It uses only the
Python standard library. The MATH adapter and the model-specific frozen stack
are separate clients of that interface.

The useful generalization is a stable contract between expensive work and the
decision rule. An action declares its maximum cost before it runs. An observation
reports what actually happened. The rule operates only on the completed prefix.
Calibration and evaluation receive correctness labels through separate
interfaces after predictions have been frozen.

## Four distinct questions

| Question | Mechanism | Evidence it provides |
|---|---|---|
| Which answer does the observed evidence support? | Deterministic support, share and margin thresholds | A reproducible choice from observed candidates |
| Can the next action fit the remaining budget? | Reservation against a declared worst-case action cost | A resource cap conditional on callbacks honoring their bounds |
| Does a fixed policy meet an error target on calibration data? | Simultaneous one-sided binomial upper bounds over a declared finite family | A conditional statistical calculation with explicit assumptions |
| Did the experiment finish and preserve its evidence? | Exact populations, immutable source identities, phase checks and artifact hashes | An auditable execution receipt |

These questions require different evidence. Agreement is not a probability of
correctness. A checksum establishes content identity, not the truth of an
answer. A compute-complete experiment can establish that a proposed method
loses. A correct budget proof does not prove that the selected answer is correct.

## Runtime contract

`Policy` contains a stable ID, budget, cost unit, action limit, minimum votes,
minimum vote share, and minimum winning margin. Its SHA256 binds every field.
Changing a threshold while retaining the name produces a different contract.

`Action` contains an ID, a positive integer worst-case cost, and a callback.
`Observation` contains an evidence ID, an answer-equivalence key, the answer,
consumed cost, and a status. Invalid or failed observations consume resources
without receiving votes. Duplicate evidence cannot earn additional votes.

`Decision` records the accepted answer or abstention, stop reason, consumed
cost, exact evidence and action IDs, support statistics, and the policy digest.
Its status must be checked before using its answer.

The runner applies these rules in order:

1. Read the next action's declared contract.
2. Stop if its worst-case cost exceeds the remaining budget.
3. Execute that action once.
4. Validate and charge the observation. A callback exception is charged the
   entire reservation. An observation exceeding its reservation invalidates
   the execution instead of producing a misleading budget certificate.
5. Update votes and return immediately if the fixed threshold is satisfied.

The runner never skips an unaffordable action to inspect a cheaper future one.
It never derives a reservation from a cached future trace's realized length.
The exact action order is therefore part of the task contract.

## Embed the policy

Add `harness` to the Python import path, or copy the standalone standard-library
module into an application whose version controls include its digest:

```python
from selective_policy import Action, Observation, Policy, decide

policy = Policy(
    policy_id="application-v1",
    budget=2048,
    max_actions=8,
    min_votes=3,
    min_share="2/3",
    min_margin=1,
    cost_unit="generated_tokens",
)

def actions(question, generator, answer_adapter):
    for sample_id in range(8):
        evidence_id = f"{question.id}:sample:{sample_id}"

        def execute(i=sample_id, eid=evidence_id):
            # The generator must enforce this maximum, including stop tokens.
            trace = generator(question.text, sample=i, max_new_tokens=512)
            key, answer = answer_adapter(trace.text)
            return Observation(
                evidence_id=eid,
                answer_key=key,
                answer=answer,
                consumed_cost=len(trace.generated_tokens),
                status="ok" if key is not None else "invalid",
            )

        yield Action(evidence_id, worst_case_cost=512, execute=execute)

decision = decide(actions(question, generator, answer_adapter), policy)
if decision.status == "accepted":
    use_answer(decision.answer, evidence_ids=decision.evidence_ids)
else:
    handle_abstention(decision.reason, consumed_cost=decision.consumed_cost)
```

This is an embedding example: `question`, `generator`, `answer_adapter`,
`use_answer`, and `handle_abstention` belong to the host application. The
repository's executable MATH adapter is
[`harness/selective_math.py`](harness/selective_math.py).

The runtime receives no gold answer. The answer adapter must also be independent
of gold and future traces. For MATH, the adapter incrementally clusters only
answers already executed. It interleaves the original eight CoT and eight
program samples, reserving the original 512-token maximum for each action.
Symbolic answer equivalence remains a heuristic judge; it is not a formal
mathematical proof.

## Calibration and deployment

Declare the complete policy family before reading calibration labels. Fit any
generator, feature transformation, answer adapter, or model selector on a
separate training population. Keep training, calibration, and evaluation IDs
disjoint and preserve their digests.

`calibrate()` evaluates every member of that family on exactly the same
calibration population. It computes a one-sided binomial upper error endpoint
for each policy at `delta / family_size` and selects the feasible policy with
the greatest coverage. Its tie breaks are error count, total cost, and stable
policy ID. No qualifying policy means `selected_policy_id=None`.

The calculation assumes policies fixed independently of calibration labels and
IID calibration examples. The endpoint uses numerical binomial inversion;
the statistical interpretation and its assumptions are not Lean theorems.
Disjoint IDs alone do not establish IID, prove absence of model-training
contamination, or turn a reused benchmark into fresh external confirmation.
The current MATH replay is explicitly exploratory.

After selection, freeze the entire configuration and evaluate it on the
reserved evaluation population. Report all of the following together:

- Coverage: accepted questions divided by all questions.
- Conditional error: incorrect accepted answers divided by accepted answers.
- Correct answers per original question, so abstention does not inflate task
  success.
- Total and mean resource consumption, including unsuccessful work on
  abstentions.
- Population, policy, family, source and artifact identities.

At zero coverage, conditional error is undefined, represented as `None`; its
conservative calibration upper bound is one. Returning no answers never
establishes a useful zero-error system.

## Frozen learned selection

[`harness/frozen_holdout.py`](harness/frozen_holdout.py) supplies a second client
for the existing stacked decoder. It fits all base choices, member choices,
regularization, thresholds and coefficients using the training partition. It
exports a reusable configuration containing coefficients, normalization and
implementation identities, then replays the configuration without gold before
computing evaluation outcomes.

Each model/domain is reported separately. The training-selected comparison
method is a deployable comparator. The best method observed on evaluation
labels is also useful descriptively, but is labeled as an observational
comparison and cannot select the deployed policy. The report never pools
correlated model/question observations into a fresh-confirmation claim.

## Applying the same interface elsewhere

| Application | Label-independent answer key | Bounded action | What still needs separate validation |
|---|---|---|---|
| Mathematical answers | Incremental symbolic equivalence class | A generation with a fixed token limit | Faithfulness of equivalence and correctness judges |
| Structured extraction | Canonical schema-valid JSON or selected field values | A generation with a fixed token limit | Whether the extracted fields match the source |
| Classification | An allowed class identifier | A capped model invocation | Calibration on the actual deployment population |
| Code generation | A declared observable behavior or test-result signature | Generation plus separately bounded execution | Hidden behavior; visible tests are not a complete specification |
| Database answering | Canonicalized result over a fixed database snapshot | A query with an enforced resource limit | Authorization, snapshot identity and query semantics |

Use a common cost unit for every policy being compared. A generated-token cap
does not cover prompt processing, program execution, reward-model forward
passes, wall time or dollars. If an application needs several resource limits,
enforce them in its action executor and retain each counter; do not collapse
unmeasured work into a token total or pretend an estimate is a worst-case bound.

## What the current evidence permits

The resource contract also has a machine-checked model in
[`lean/Prlm/Budget.lean`](lean/Prlm/Budget.lean). Ten theorems prove reservation
fit, cumulative spend, exact accounting, prefix consumption and stability after
acceptance or budget stopping. The cumulative bound follows from local honest
action bounds. It does not assume that the final budget is already satisfied.
The [correspondence note](lean/BUDGET-CORRESPONDENCE.md) states the differences
between the Lean model and Python: the implementation is separately tested,
not formally refined to the model, and unreported side effects and external
billing remain outside the theorem.

The repository records the original methods' losses alongside the new tools.
The CPU MATH replay has a fixed 18-policy family and a 125-question calibration
partition plus a separate 125-question evaluation partition. At the declared
10% error target and 5% family failure level, no policy qualifies on calibration.
Evaluation tables for unselected policies remain exploratory diagnostics.
See the complete retained evidence in
[`out/value/math-primary-cpu-selective/`](out/value/math-primary-cpu-selective/).

This implementation combines established ideas—deterministic replay, selective
prediction, bounded actions, held-out selection and reproducible artifacts—into
a coherent PRLM interface. The repository does not claim that these components
are individually novel, that the finite measured frontier is globally optimal,
or that adding more candidate methods guarantees improved accuracy.

## Live context and policy integration

[LIVE-INCREMENTAL.md](LIVE-INCREMENTAL.md) scopes snapshot-pinned context,
incremental policy evaluation, current eligibility, shared reservations, and
policy qualification around this interface. `decide(actions, policy)` remains
the ordered affordable-prefix baseline. Adaptive scheduling has a separately
identified contract and cannot silently change that baseline's lookahead,
action order, stopping, or accounting behavior.

The supplied [reference](docs/live-incremental/REFERENCE.md) reuses this
module's `Decision` through `live_incremental.accept_selective`. It requires
an accepted decision and current publication eligibility for a specific
action, then returns the original decision unchanged. It does not establish
that the observations were generated under the current context, guard
callbacks that already executed, or authorize an external side effect.
Those are explicit production-adapter and effect-transaction milestones.

The [general incremental runtime](docs/live-incremental/GENERAL-RUNTIME.md) adds
`prlm.selective-replay@1`: it runs this same `decide` implementation over declared
action metadata and lazily read completed observations. Unconsumed future
observations are not dependencies. Reused observations retain their evidence IDs
and logical cost; no new independent vote or financial refund is inferred.

`incremental_policy.Controller` is a separate policy-synthesis view over the same
runtime. It evaluates complete coupled configurations, supports exact rational
objectives and constraints, retains dominated candidates for later revival, and
checks finite coverage before claiming an optimum. Weight edits reuse candidate
evaluations. Counterfactual context/policy changes run in isolated forks. The
arithmetic checker, current-receipt validation and cold semantic audit have
distinct scopes, documented in the general runtime guide.

The [reactive policy architecture](REACTIVE-CONTEXT-POLICY.md) adds
`contingent_policy.Planner` for programs that acquire observations and select
different continuations. Each finite information-state/resource/horizon node is
an ordinary shared Runtime computation. Exact supplied stochastic or adversarial
semantics and weighted/lexicographic additive preferences determine the value;
explicit unknown/partial statuses preserve omitted alternatives and safety facts.
`lower_beliefs` combines indistinguishable observations before another action is
chosen, preventing a latent-state simulation from giving the controller
information it could not observe.

This extends the family of supported decision interpreters. It does not change
the legacy selective policy's ordering, stopping, calibration or recorded costs.
`live_knowledge` can supply current evidence and source coverage to eligibility
guards. `reactive_execution.Actuator` can reserve local capacities for an exact
derived action, recheck its interpretation/current permission and record an
outcome. A provider adapter still needs its own authenticated observations,
remote idempotency/fence and reconciliation with the existing HF accounting.

## Retained contingent policies and randomized selection

[`contingent_frontier.Frontier`](docs/live-incremental/CONTINGENT-FRONTIER.md)
retains policy tradeoffs before a preference is applied. Weighted/lexicographic
minimax selection and monotone metric limits read one maintained frontier.
Adversarial policies carry attainable payoff envelopes. A whole coordinatewise
worst vector is never presented as an outcome unless it is actually attainable.
The policy class and envelope order are explicit in every result.

[`contingent_mixture.Mixture`](docs/live-incremental/CONTINGENT-MIXTURE.md) permits
exact rational distributions over those policies under expected limits. Finite
simplex-vertex enumeration has its own cap/completeness claim. An explicit
rational or integer draw selects a checked pure continuation; neither actual
randomness nor execution is manufactured by optimization. Expected limits must
not be reused as hard limits on each sampled execution.

The [context compiler](docs/live-incremental/CONTEXT-COMPILER.md) and
[generation binding](docs/live-incremental/GENERATION-BINDING.md) connect current
context/policy selection to exact PRLM invocation arguments. The selected route's
model and action association is an admitted premise; statistical qualification
remains independent. This extension preserves all existing selective-policy
ordering, evidence, calibration and logical-cost semantics.
