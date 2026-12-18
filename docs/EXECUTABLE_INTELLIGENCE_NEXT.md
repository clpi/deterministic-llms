# Next architectural experiment: familiar programs, one evidence-governed graph

**Status: proposed, not implemented.** This document changes neither the active
EVAL nor its frozen producer, `97cbc219c347a1391e72ef439aaef3a9ef7b9e7d`.
It specifies the next hypothesis after the architecture in
[EXECUTABLE_INTELLIGENCE.md](EXECUTABLE_INTELLIGENCE.md) and the bounded guarantees
in [EXECUTABLE_LEARNING_PROOFS.md](EXECUTABLE_LEARNING_PROOFS.md).

## Decision and evidence

The highest-leverage next change is a **typed compiler boundary between the
model and the existing executable graph**, initially accepting a familiar,
restricted SQL frontend. The model proposes a declarative procedure; deterministic
compilation resolves names, field provenance, types, and graph structure. The
existing Runtime, contract authority, checking, retained obligations, and Journal
continue to govern execution. This removes a demonstrated construction bottleneck;
it does not itself establish a transformative product advantage.

The complete amended DEV run admitted one of six initial tasks, using 11 physical
model calls and 4,405 generated tokens, as independently reproduced in its
[verification report](../results/executable-relations-hf/dev-v3/VERIFICATION.json).
Inspection of its retained RESULTS and inference records shows the failure modes.
Orders and events failed field-path
validation; access referenced an intermediate node as an undeclared input. Each
of those three tasks repeated identical invalid output on its second, different
prompt, despite receiving the relevant compiler diagnostic. Eligibility first
omitted a required join and produced an unresolved result, then emitted duplicate
JSON fields. Reconciliation produced two executable but incorrect proposals;
ranking succeeded. The wider evidence boundaries are described in
[ADVERSARIAL_REVIEW.md](../results/executable-relations-hf/ADVERSARIAL_REVIEW.md).

Consequently, grammar is a substantial obstacle, and semantic mistakes remain.
Active counterexample discovery cannot evaluate a program that does not lower.
More proofs about admission cannot supply a missing procedure. A compiler frontend
is the best immediate intervention; neither syntax success nor this six-task
observation proves generalization. DEV contains initial states only and cannot
measure the benefit of retaining history.

## One compiler and one execution model

Start with a closed SQL subset covering projection, predicates, joins, `UNION ALL`,
grouping, `DISTINCT`, presence-based `NOT EXISTS`, and explicit ordering/limits.
Lower it into the existing relational operators; introduce no second query
runtime or independent evidence store. Keep the JSON representation available as
an inspectable interchange format and experimental control.

The application supplies authoritative input/output schemas and the behavioral
contract. The compiler resolves intermediate names and nested join fields, checks
operator signatures, and constructs the output shape explicitly. A shape inferred
only from observed data requires runtime guards on later inputs. A well-typed
program still needs independent semantic qualification.

Specify bag multiplicities, numeric behavior, missing values, ordering ties, and
resource bounds precisely. Unsupported or ambiguous SQL must be refused; SQL
`NULL` behavior and implicit coercions must not silently change the current
semantics. General syntax examples may teach the interface. Task-specific
reference plans and oracle outputs must not enter synthesis prompts.

Version the frontend, lowering rules, and semantic operators. Preserve source
provenance through lowering so diagnostics identify the failed source operation.
Test semantic preservation against an independent implementation over supported
finite inputs. A future mechanized lowering theorem needs explicit source and
target semantics; proving that accepted text parses would be insufficient.

The extensible mechanism is ordinary source languages lowering into one contracted
semantic graph. Additional domains should introduce justified semantic operators
and their checking obligations, rather than accumulating unrelated evaluators.
Unresolved contextual decisions remain model proposals subject to the same
qualification and effect authority.

## From repeated tasks to transferable capabilities

Today, retention is scoped to exact task/contract identity. Similar tasks do not
automatically share learned procedures or their evidence. The frontend therefore
creates a foundation for transfer; it does not deliver transfer by itself.

The next composition boundary would name a parameterized capability by its
behavioral contract, typed arguments/results, preconditions, allowed effects,
semantic versions, and evidence requirements. Invocation binds current inputs
and authority separately from the reusable implementation. Structurally identical
normalized graphs can share implementation identity; matching names, types, or
natural-language descriptions cannot establish behavioral equivalence.

Cross-task reuse requires checking that the caller satisfies the capability's
preconditions, that effects remain permitted, and that its qualification applies
to the present environment. Unknown compatibility returns to qualification or
blocks. Retained examples cannot be transferred between different contracts
without an explicit compatibility argument. A proof or certificate may discharge
some obligations; its premises remain tracked dependencies.

Keep implementation identity, behavioral identity, and an invocation's authority
distinct. Two callers may share executable bytes while requiring different
qualification and permissions. A matching graph digest is a content-identity
check under the hash assumptions and verified semantic-version binding; it does
not prove equivalent intent, input truth, or permission. Cached evidence can be
reused only for the proposition and
premises that produced it; sharing a program does not transfer a caller's authority.

This follows the project's world-transition principle: reusable knowledge includes
the observations and assumptions under which it remains valid. A semantic change
invalidates the affected claims. The ambitious product is an accumulating library
of procedures with inspectable, revocable evidence. Breadth comes from a common
interface for proposing, checking, composing, and invalidating capabilities;
it does not mean every task has a decidable checker or a discoverable finite program.

## The broader product and its generalization tests

The proposed product promise is: **describe an outcome once; maintain a result
and its evidence as inputs change, expose invalidation or unresolved work when
qualification is unavailable, and let successful procedures become reusable
capability.** For example, a continuously maintained release-readiness
view could combine dependency queries, test evidence, resource constraints, and
an authorized publication. A changed dependency should identify which claims
need rechecking; a changed policy should requalify the affected decision. Actual
external effects still pass through the existing effect boundary. This example
is a product target, not a delivered connector or a result of the relational
benchmark.

This requires several different forms of generalization. Test them separately:

| Generalization | Evidence needed | Present scope |
|---|---|---|
| New values under one contract | Correct outputs across unseen values and updates, with all maintenance costs included | Covered by the frozen EVAL design; its outcomes must be reported without extrapolation |
| New parameterized contract instances | One implementation reused across independently held-out parameter bindings with checked compatibility | Proposed; current retention uses exact contract identity |
| New compositions | Previously learned operators/capabilities combined in held-out dependency structures | Proposed; authored family variants do not establish this |
| New domains | A domain adds an evaluator/checker contract while preserving the same admission, provenance, and effect rules | Numeric and relational interfaces exist; broad domain transfer remains unmeasured |
| New generators | The same contract and checking path works with independently pinned model families at matched budgets | Proposed; the fresh experiment uses one pinned 7B model |

Each level should reduce *additional* synthesis or maintenance effort at matched
correctness, rather than merely increasing the number of stored artifacts.
Measure the fraction of new tasks served by an already qualified implementation,
new model calls per accepted capability, affected computations per source change,
and total cost per successfully maintained trajectory. A growing library whose
lookup and requalification costs exceed fresh construction has failed the product
hypothesis even if its code inventory is impressive.

The most ambitious extension is active capability improvement within the same
graph: identify an unresolved contract obligation, choose a permitted experiment
or a distinguishing input, retain the observation, propose a local repair, and
recheck its affected dependency cone. Existing resource policies can govern experiment choice.
This is a proposal for active experimental design, not a new source of truth:
the model may propose a test but cannot make its own expected answer authoritative.
A finite candidate pool can sometimes be reduced quickly by distinguishing tests;
the current finite-pool theorem supplies no such split-quality or unrestricted
model-efficiency guarantee. A separate experiment must measure whether selected
tests outperform passive case accumulation after their acquisition costs.

An architecture can offer this common interface across domains while its useful
competence remains uneven. The route to breadth is shared semantics and explicit
compatibility evidence, followed by held-out transfer measurements. A universal
wrapper, an expressive language, or a large collection of examples is insufficient
evidence by itself.

## Full cost and guarantee limits

For a stable contract served over `N` updates, use the accounting model

`C(N) = S + N*K + sum_r(S_r + k_r*H_r) + J(N)`.

`S` includes initial synthesis and qualification, including failed attempts.
`K` includes current execution, checking, and dependency validation. `S_r` is a
repair proposal's model, compilation, and current-case qualification cost;
`k_r*H_r` is its additional retained-case replay cost. `J(N)` includes persistence,
source-cut capture, and recovery. Count shared work once and report measured
components in consistent units. Reference execution used by checked incremental
repair belongs in these costs.

If independently generating and qualifying each fresh answer costs `B`, reuse
breaks even only when

`N*(B - K) > S + sum_r(S_r + k_r*H_r) + J(N)`.

If `B <= K`, amortizing synthesis alone cannot win. Even with negligible startup
and repairs, the speedup is bounded by `B/K`. A 100-fold all-in improvement requires
recurring execution, checking, and dependency costs below one percent of the
fresh-answer cost. Saving model tokens does not establish that condition.

The present benchmark's exact oracle computes the answer independently: checking
can cost solving. An available handwritten oracle is also a strong zero-model-call
baseline. Product value requires workloads where independent qualification is
available and the full economics favor reusable execution; the benchmark cannot
establish that for arbitrary tasks.

Retention adds work relative to equally capable current-only repair. It pays when
avoided failures and future repairs exceed historical checking and storage costs.
If cases and repair proposals both grow linearly with updates, replay can require
quadratically many case checks. The current finite capacity instead refuses further
growth; it cannot silently forget obligations. Persistent source history also has
a cost. Compressing evidence requires a sound replacement argument, not deletion
of inconvenient examples.

The proved guarantee covers admitted programs on retained known obligations under
the same contract. It does not cover unseen inputs. The finite-candidate progress
theorem does not bound an unrestricted model's calls or imply convergence. New
contracts incur new synthesis/qualification costs until cross-contract reuse is
implemented and justified.

The [DEV cost diagnosis](../results/executable-relations-hf/dev-v3/COST_DIAGNOSIS.md)
now identifies an additional concrete problem: repeated raw inference observations
dominate stored event/state JSON. A separate
[offline codec experiment](../results/executable-relations-hf/dev-v3/payload-spike/README.md)
preserves exact records while reducing six journals from 39,796,736 to 3,239,936
bytes, versus 10,350,592 with ordinary per-body compression. Its construction and
readback costs increased. The codec operates after full serialization and does
not remove runtime snapshot cloning, canonicalization, or hashing. Therefore it
does not justify inserting compression into the serving path as a speed fix.
A [bounded local profile](../results/executable-relations-hf/dev-v3/offline-profile/README.md)
subsequently found about 81% of instrumented audit/replay time inside canonical
JSON validation/encoding for each of two copied journals. It identifies repeated
whole-state processing as a concrete target without attributing the original
worker's unallocated time or measuring normal answer latency. A future structural
sharing design must preserve source cuts, original observations, and publication
identity while showing lower complete maintenance cost on the serving path.

## Frozen comparison and failure criteria

Run no additional model calls for this proposal. After the current EVAL, freeze a
separate protocol with untouched evaluation trajectories, source/model revisions,
budgets, checkers, and analysis before collecting outcomes.

Use a factorial comparison:

| Factor | Conditions |
|---|---|
| Frontend | Current unconstrained JSON; grammar-constrained JSON; restricted SQL |
| Reuse policy | Synthesize once; current-only repair; retained repair |
| Generator | Current pinned model; one separately pinned stronger coding model |

Keep semantic expressiveness, input information, oracle access, and repair budgets
matched. Charge constrained decoding, compilation, failed calls, historical
qualification, and persistence. Report model tokens and all-in serving costs
separately; compare cost/coverage frontiers when model prices differ. Keep the
handwritten reference and an ordinary reusable-program implementation as controls.

Measure valid lowering, initial qualification, complete correct trajectories,
repeated failed candidates, repair calls, retained-case regressions, and total cost
per completed trajectory with unsuccessful work included. Include unseen parameter
values, duplicate multiplicities, semantic revisions, and held-out compositions;
claim new-family transfer only after evaluating genuinely held-out families.
Resample whole trajectories, not correlated states, for uncertainty estimates.
Predeclare allocation across families and methods and test the worst-case retry
budget before the next full run. Report exposure by family whenever a deadline
cuts evaluation short: a score over all planned cells retains honest accounting
but does not correct order-dependent missing evidence. Do not interpret an
unvisited family as an observed model failure or an early-family result as
domain-wide generalization.

Falsify the immediate hypothesis if better lowering does not improve correct
completion or the cost/coverage frontier. Falsify the retained-learning advantage
if matched synthesize-once or current-only repair performs as well after all costs.
Any incorrect ready publication invalidates the qualification claim. Better SQL
generation alone earns no credit for retention, transfer, or an orders-of-magnitude
product improvement.

## Prior art and claim boundary

[ReaComp](https://arxiv.org/abs/2605.05485) induces reusable symbolic synthesizers
from reasoning traces and amortizes their construction across tasks.
[SkillCompiler](https://arxiv.org/abs/2610.39508) compiles suitable skill operations
into validated programs and reuses assets under operation contracts.
[REVISE](https://arxiv.org/abs/2609.00643) uses dependency provenance and commit-time
revalidation to preserve valid work across revisions. These overlap substantially
with the broader thesis; reusable programs and validity-guided recovery are
established directions. The defensible opportunity is a coherent implementation
with stronger explicit contracts, reproducible guarantees, and measured gains
against these strong alternatives. Novel priority and universal superiority remain
unestablished.

[PICARD](https://aclanthology.org/2021.emnlp-main.779/) already constrains SQL
generation with incremental parsing. [Grammar-Aligned Decoding](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2bdc2267c3d7d01523e2e17ac0a754f3-Abstract-Conference.html)
shows why grammar validity alone does not preserve the model's conditional
distribution or ensure high-quality outputs. The proposed frontend must earn its
place through measured correctness and cost; constrained syntax itself is not
a novelty claim or a substitute for semantic qualification.
