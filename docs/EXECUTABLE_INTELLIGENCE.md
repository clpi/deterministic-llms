# Executable intelligence: the architectural bet

## Decision

Make PRLM accumulate independently checked procedures and the conditions under
which they remain useful. A model supplies proposals; the existing semantic
runtime maintains the executable result, its observed dependencies, its
qualification, and its resource history. Repeated work should increasingly be
performed by retained programs whose behavior can be inspected and checked.

The product hypothesis is that this reduces the amount of neural inference
needed to maintain a useful outcome as the world changes. The stronger learning
hypothesis is that retaining successful cases and known counterexamples improves
repair without losing earlier behavior. The second hypothesis must be tested
against a program generated once and against equally budgeted current-only
repair. Neither hypothesis follows from a successful arithmetic fixture.

This change implements the next testable slice: actual model-authored relational
programs, exact contract-scoped historical obligations, explicit unknown
outcomes, durable inference accounting, and independent evidence replay. The
[experiment contract](../tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json) was frozen
before fresh model execution. Its results belong in
[the experiment report](../results/executable-relations-hf/README.md); this
architecture document does not assume that the experiment succeeds.

## The unit of retained capability

A useful retained capability consists of five things:

1. A task contract: intended outputs, declared inputs, independent checker,
   checker parameters, and authority requirements.
2. An executable program, lowered into the existing versioned dependency
   runtime, with its exact source and provider observation.
3. Recorded source cuts on which a candidate must continue to satisfy the
   contract. Their context includes tracked hidden checker observations.
4. Current execution and checking evidence. A historical success does not grant
   current permission or authenticate new input facts.
5. Resource and recovery state: reservations, actual observations, unsettled
   liabilities, admission results, and publication history.

The current implementation does not accept a model's declaration that its own
program is correct. The application registers a pure checker. The model sees
public task semantics, logical inputs, the program grammar, and bounded feedback
about its own previous proposals. Private checker parameters and private
diagnostic reasons are not inserted into repair prompts.

The same program may continue to work when values, row identities, groups,
multiplicities, joins, or ordering outcomes change. Changing the contract creates
a separate obligation set. Restoring the old contract restores its old set.
An absent source, withdrawn authority, or unresolved historical execution has an
explicit refusal or unknown path. It is never silently converted into success.

## A single runtime path across broader tasks

The new relational adapter lowers plans into the relation kernels already used
by PRLM. It supports projection, expression mapping, filtering, union, joins,
anti-joins, grouping, distinctness, arrangement, and multiplicity-aware limits.
There is no second relational evaluator hidden behind the model interface.
Programs use logical input names and bounded JSON; they cannot directly name
arbitrary Journal facts, execute Python, or call a network service.

The same Work/Journal/Actuator path used by the numeric compiler handles proposal
admission, source changes, rejected plans, publication, restart, and unsettled
calls. The six experiment families exercise different compositions of these
operators: order calculation, access changes, event analytics, reconciliation,
ranking, and eligibility. They are authored families with held-out variants and
finite changes, not a sample of all human work.

Bounds remain explicit: plans have bounded graph and expression sizes, materialized
relations have bounded rows and bytes, and retained cases have a configured
capacity. Capacity exhaustion refuses further admission without dropping old
obligations. This is deliberately a controllable execution substrate. Adding an
evaluator for another artifact type requires an implementation and its own
checking and observation contract.

## Learning that preserves observed behavior

Let a case include its frozen context, and let `check(p,c)` be an observation in
`{accepted, rejected, unknown}`. A repair may be admitted only when it is accepted
on the current case and every retained case for that contract. Known rejection
removes the exact proposed program from future eligibility under that contract;
unknown evidence cannot refute it. Future proposals still need positive checks.

The [Lean development](EXECUTABLE_LEARNING_PROOFS.md) proves properties of the
concrete filtering and selection functions over arbitrary program, case, and
result types. It derives preservation of retained acceptance, strict elimination
of a refuted finite-pool candidate, a finite elimination bound, and trace-based
qualification reuse. It also proves a concrete counterexample to universal
correctness from finite examples. Python's Journal/capture implementation is
tested against these boundaries; it is not formally refined into Lean.

The implementation preserves the actual source context used by the checker.
During candidate admission, a non-candidate observation that differs between
the staged runtime and the recorded source cut causes refusal. This prevents a
temporary admission fact from poisoning the corpus as a false counterexample.
Publication first retains the currently checked case. Reopening a journal
preserves the obligations and charges, and retrying promotion of an already
settled observation does not repeat the provider call.

Observation capture is explicit. `answer()`, `observe()`, and `publish()` record
checked source cuts as obligations. `current()` and direct Runtime demands are
read-only inspections; seeing a ready result through those inspection APIs alone
does not add that input to the history. Product flows that promise nonregression
for an observed result must use a capture API.

This is learning through constrained program revision. It changes the external
capability state; it does not update neural weights or prove that the generator
will eventually find a good program. The finite-pool theorem does not bound an
unrestricted language model's future proposals or bills.

## Where a large improvement could come from

For a repeated workload with N updates, the relevant comparison includes all
construction, checking, repair, persistence, and inference costs:

```
retained cost = initial synthesis + execution/checking over updates
                + repair synthesis + retained-case qualification + persistence
```

A high repeated-inference cost can make the initial construction cost amortize
quickly. If one correct generated program handles the entire workload, an ordinary
synthesize-once system gets that advantage too. PRLM must justify its additional
machinery through changing data and contracts, reliable repair, dependency reuse,
publication correctness, or recovery. A handwritten correct program remains an
essential zero-model-call floor.

The present relational benchmark uses a full independent oracle to score and
qualify outputs. Its correctness evidence does not establish that production
checking is cheaper than solving. The runtime's default checked-repair mode also
executes reference work, and the experiment records cold-audit overhead. A
callback-count ratio cannot be presented as GPU latency, dollar savings, or an
asymptotic improvement.

A productive first deployment should therefore have repeated valuable work,
observable changes, and an independently meaningful check already available:
tests, a declarative rule set, a simulator, a constraint solver, or a known
reference implementation. Free-form persuasion, taste, and open-world factual
judgments require different evidence; a Boolean wrapper does not manufacture a
reliable checker for them.

## Research context and the contribution to test

Reusable symbolic solvers and compiled agent procedures already have substantial
prior art. [ReaComp](https://arxiv.org/abs/2605.05485) induces reusable symbolic
synthesizers from reasoning traces. [SkillCompiler](https://arxiv.org/abs/2610.39508)
compiles executable operations and reuses validated program assets.
[REVISE](https://arxiv.org/abs/2609.00643) preserves valid portions of structured
agent workflows across revisions using dependency tracking and revalidation.
Counterexample-guided synthesis and incremental computation are established
ideas. Their presence here is not a novelty claim.

The contribution worth testing is the combination on PRLM's existing execution
path: actual neural proposals, versioned semantic programs, contract-scoped
nonregression obligations, incremental relational execution, exact source
context, and durable inference accounting. A convincing advantage must survive
strong reusable-program comparisons and independently replayed evidence.

The experiment makes that test concrete. All neural methods use the same pinned
weights, tokenizer, chat template, batch-one native Idol selector, and decoding
rule. Every physical attempt is retained, including malformed output, refusal,
timeout, and unsettled liability. Whole-contract trajectories are the primary
unit of comparison. Incomplete and difficult trajectories remain in the
denominator. Finite authored-task evidence is reported at its actual scope.

## Expansion criterion

The next domain should reuse the same evaluator/checker/observation contract and
add useful capabilities with a small semantic surface. Each expansion needs an
independent correctness argument, adversarial source-change tests, a strong
ordinary software baseline, and measured total cost. Shared artifacts across
tasks, automatically proposed distinguishing tests, stronger proof certificates,
and native specialization are plausible extensions, not delivered results of
this change.

The long-term goal is a system whose useful checked capability grows with work
performed and whose repeated neural effort falls as reusable procedures
accumulate. This release supplies a broader execution substrate, a precise
nonregression rule, and a falsifiable end-to-end experiment for that goal.
