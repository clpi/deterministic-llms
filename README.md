# deterministic-llms (PRLM)

Parametric deterministic language models: generation as a deterministic
function of the content and a few named, meaningful weights, decided by a
certified best-first rule and rewritable incrementally.

## Single-pass prediction with reference memory

[Run the continuation decoder](docs/CONTINUATIONS.md) with your own text
or a pinned reference corpus. One frozen model and one KV cache supply
token probabilities and three layers of residual evidence. A 59-coefficient
readout combines them with candidate continuations from the prompt and
the reference corpus. No adapter weights are loaded for generation.

[Measurements](out/continuation/RESULTS.md) cover Pythia-70M, SmolLM2-135M
and GPT-2 on disjoint Transformers and SymPy files and WikiText-2 article
windows. They include matched retrieval controls, results by context
overlap and CPU replay against the two-pass portfolio.

## Switching predictors and identifying program behavior

[Run the decoder or query a black box](docs/BEHAVIOR.md). A single model
pass supplies eight predictors. The switch controller tracks all paths
through them, with a cumulative log-loss bound for each path. A separate
finite-program solver uses model probabilities to choose questions and
checks the minimum feasible query cost for each budget.

* [Original and disjoint source completion](out/switch/RESULTS.md)
* [Real method-name holes without reference answers](out/behavior/METHODS.md)
* [Exact query costs, alternatives and decision trees](out/behavior/POLICIES.md)

## Unified deterministic adaptive computation

One constrained coordinate atlas composes activation, sparse/low-rank weights,
normalization, attention, memory, residual, routing, precision and readout
effects across global/task/context/token/iteration scopes. The existing
reactive Runtime now tracks individual layer transitions. A shared bounded
admission loop validates analytic, feedback, equilibrium, amortized, secant
and direct verifier-driven proposals against actual inference observations.

See [architecture, API, measurement and remaining obligations](docs/ADAPTIVE_COMPUTE.md).
The 30-run random-initialization qualification reduced layer evaluations
from 2,160 to 510; it did **not** improve the declared hard predicate.
An exploratory wider atlas on another 30 runs improved that predicate from
1/30 to 22/30. Both results are retained.
No pretrained quality or wall-clock speed advantage is claimed.

## Calibrated activation history on pretrained decoders

[Run the saved adapters](docs/PREFIX_FIELD.md) for Pythia-70M,
SmolLM2-135M and GPT-2. One decoder pass supports token history,
residual similarity and feedback from completed predictions. An
optional mode preserves the rank-four adapter's greedy decisions.
Compare [CPython package transfer](out/transport/PACKAGES.md) and
[Transformers source completion](out/transport/CONTEXT.md), including
the simpler token-only correction and tuned caches.

## Causal activation transport

[Run a cached stream](docs/TRANSPORT.md) with four extra values per
layer. The same bounded update combines local MLP activity with the
previous token and the preceding layer. [Held-out code results](out/transport/RESULTS.md)
compare it with frozen inference, channel modulation, rank-four LoRA
and a separately trained controller without either connection.

## Learned activation controls on pretrained models

[Run the saved recipes](docs/FOLDED_ACTIVATIONS.md) on GPT-2, Pythia-70M
and SmolLM2-135M. Each decoder MLP has per-channel input scales, offsets
and output gains. Compile them into adjacent projections, switch levels
during generation or run nonlinear programs and inverse queries on top.
An optional corpus readout adjusts token probabilities from prefix counts.

[Measurements and limitations](out/folded/RESULTS.md) include 36 methods
on shared inputs, a longer 12-variant comparison, a separate corpus
follow-up and exact checks of 27 program branches. Lower prediction loss
sometimes came with fewer correct tokens or more CPU work.

## Nonlinear reconfiguration on pretrained decoders

[Run a live schedule or solve a guarded inverse query](docs/DEEP_RECONFIGURATION.md)
on GPT-2, Pythia-70M and SmolLM2-135M. One register program describes
activation functions, channel interactions, projection updates and residual
edits. Branches reuse matching decoder prefixes. The [fresh benchmark](out/deep/RESULTS.md)
compares 18 methods and checks 432 candidate logits tensors against cold execution.

## Pretrained adaptive execution

The shared coordinate atlas now realizes actual GPT-2, Pythia and SmolLM2
checkpoints, with gradient proposals, conditional lexical-memory profiling,
and exact fixed-context suffix repair. Two disjoint WikiText campaigns
compare against frozen inference, cache, temperature, joint/activation
gradient, pattern, rank-4 LoRA and soft prompts. The small follow-up's
profiled joint method improves over frozen on all three checkpoints but
does not beat every comparator; both the initial negative results and
follow-up are retained. Actual checkpoint suffix repair is bitwise checked.

See [architecture, actual checkpoint results and reproduction](docs/PRETRAINED_ADAPTATION.md).

## Causal state-portfolio inference

Realize multiple bounded atlas states, factor their readout and contextual
memory predictions, and update a causal evidence posterior over the same
state graph. Sum-product marginalization and max-product path accounting
have linear leaf complexity; vocabulary work is shared across factors.
The fixed-path log-loss bound has an explicit prior and transition cost,
not a claim of universal prediction superiority. Qualification includes a
separate WikiText validation split, untouched test rows, and Pythia-410M.

The same conditional computation semantics now extend to exact sparse
corpus evidence, independently evolving correlated activation/program and
evidence coordinates, a transactional live decoder, and a lazy argmax
certificate over omitted worlds. The complete three-checkpoint corpus
campaign ranks first among 23 measured methods/configurations on each
checkpoint. The no-recalibration confirmation ranks first on all three
across 18 held-out rows per model, with a document-clustered matched-corpus
Holm-adjusted p of 0.00121. This is a training-corpus-enabled WikiText-2
result, not a pretrained-only or universal superiority claim.

See [state portfolio, mathematical contract, benchmark and limitations](docs/STATE_PORTFOLIO.md).

## Exact control paths and inverse generation

[Compile a neural control path](docs/CONTROL_PATH.md) to find every setting
that changes a continuation, count admissible per-token schedules and solve
minimum edits while preserving other prompts. The CPU example trains a small
conditional head on the existing A2 architecture. Its executable checker
covers all integer ticks on each observed path. The results include the
output-bias baseline and the limits of the observed language quality.

## Parametric neural operators

The existing architecture harness now admits scoped activation programs and
joint weight deltas at token boundaries. Its reactive reference session uses
the same dependency Runtime for prospective parameter updates, retroactive
repair, cold replay and integer decision receipts. A finite token-conditioned
policy provides a reproducible fitting and generation path.

See [parametric activation operators and qualification](docs/PARAMETRIC_ACTIVATIONS.md).
The bounded experimental evidence covers ten small architecture configurations;
it does not establish pretrained-scale quality improvement or inference speedup.

## Persistent executable answers

PRLM now turns a proposed procedure into a durable executable answer. New input
values run through the retained program and an independent current-result
checker. Source changes repair affected expression nodes; task changes can ask
for a new program. Revocation, restart, failed admission and uncertain provider
completion share the existing Runtime, Journal and resource accounting.

The SDK accepts the existing LM generation interface and retains exact prompts,
token IDs and observed charges. The bundled persistent CLI starts with checked
procurement and scheduling workbooks:

```sh
python harness/executable_work_cli.py --db /tmp/work.sqlite init --template procurement
python harness/executable_work_cli.py --db /tmp/work.sqlite answer --fixture
python harness/executable_work_cli.py --db /tmp/work.sqlite update --values '{"quantity": 250}'
python harness/executable_work_cli.py --db /tmp/work.sqlite show
```

`--fixture` is an explicitly authored demonstration program. Across 256 novel
updates, two such program proposals replace 258 exact-request fixture calls;
including contract re-admission and lifecycle controls, the count is 3 versus
261. All 258 main snapshots match independent references and cold evaluation.
These are **fixture integration measurements**, not neural inference speedups.
A conventional program supplied from the start needs zero model calls.

- [API, product rationale, real LM adapter and correctness boundaries](docs/live-incremental/EXECUTABLE-WORK.md)
- [Reproducible workload results](out/executable-work/RESULTS.json)
- [Validation and source identities](out/executable-work/README.md)

## Model-authored programs and retained obligations

The same Work/Journal/Actuator path now admits bounded relational programs over
the existing join, aggregation, ordering, and change kernels. A repair must satisfy
the current checker and the retained source cuts for its exact contract. Unknown
evidence blocks admission; contract revisions and restored contracts keep their
own obligations. The Lean development proves observed nonregression and explicit
finite-pool elimination properties, with a concrete counterexample to inferring
universal correctness from finite examples.

Fresh Qwen2.5-Coder-7B-Instruct development inference accepted **1/6** initial
tasks after the declared protocol amendment: **11 calls, 4,405 generated tokens**,
zero incorrect ready outputs. Complete artifact recovery and independent replay
passed. This is a weak synthesis-quality result, and earlier failed runs remain
retained. The held-out comparison against direct answers, synthesize-once programs,
and current-only repair ended at its deadline with incomplete evidence under the
unchanged producer and model. No held-out superiority result is admitted.

- [Experiment results, negative evidence, resources, and offline reproduction](results/executable-relations-hf/README.md)
- [Architecture and economic hypothesis](docs/EXECUTABLE_INTELLIGENCE.md)
- [Exact proof guarantees and implementation boundary](docs/EXECUTABLE_LEARNING_PROOFS.md)
- [Proposed next compiler experiment and falsification criteria](docs/EXECUTABLE_INTELLIGENCE_NEXT.md)
- [Measured development costs](results/executable-relations-hf/dev-v3/COST_DIAGNOSIS.md), [exact offline storage tradeoff](results/executable-relations-hf/dev-v3/payload-spike/README.md), and [local audit/replay profile](results/executable-relations-hf/dev-v3/offline-profile/README.md)

## Automatic structural specialization

Ordinary finite expression programs now compile automatically into scoped,
evidence-dependent factor computations. The same Runtime derives interacting
separator messages, preserves public objectives and canonical choices, and
falls back to retained residual search when a local expression is too dense or
current sources cannot safely support eager constraint evaluation. A tracked
qualification guard preserves short-circuit behavior, including skipped missing
or malformed sources, before factor work begins.
An independent checker derives global coverage from local evaluations and
compatible joins. The unchanged Hugging Face DEV program closes all
**114,415,582,592** assignments with **266** local rows and **6,048** pair visits.

- [Architecture, API, observer law and proof boundaries](docs/live-incremental/STRUCTURAL-SPECIALIZATION.md)
- [Measured results and integrated qualification](out/structural-search/README.md)

```python
result = search.optimize()
search.update_sources({"measurement/cost": corrected_cost})
updated = search.optimize()
```

## Live incremental context and policy

[REACTIVE-CONTEXT-POLICY.md](REACTIVE-CONTEXT-POLICY.md) is the current architecture:
PRLM maintains evidence about an evolving situation and a program for acting
within it. Context, policy, source coverage, counterfactuals, resource reservations
and outcome feedback share one versioned dependency runtime and journal.

The implementation now includes four-valued source evidence and temporal
coverage, atomic knowledge subscriptions, general graph publications, checked
algebraic repairs, signed-bag joins and aggregates, exact contingent policies,
finite Bayesian belief lowering, and a local reserve/claim/reconcile protocol.
The executable example follows a decision from admitted evidence through a
conflict, blocked dispatch, resolution, uncertain completion and observed feedback.

The current strengthening compiles permission-aware context layouts with exact
whole-prompt tokenization, maintains contingent Pareto/envelope frontiers
independently of preferences, solves exact rational policy mixtures under
expected limits, and binds the chosen context/policy to PRLM generation arguments.
Journal persistence now uses checked state deltas and periodic checkpoints.

The [integration landing](docs/live-incremental/INTEGRATION-LANDING.md) combines
joint decisions with retained search and observed branch resource settlement.
The [Journal admission bridge](docs/live-incremental/JOURNAL-INFERENCE.md) brings
legacy realized observations and exact policy revisions onto the same durable
authority, with original evidence identities, logical replay costs and physical
execution charges kept explicit.

The [joint decision program](docs/live-incremental/JOINT-DECISION-PROGRAM.md)
now optimizes context and observation-contingent actions together, including
rational mixtures across contexts. Its interacting factor interpreter retains
separator assignments and resumes capped construction through the same Runtime.
A recorded choice survives execution as its original witness: outcome accounting
and child advancement commit together. The real retained HF cascade reproduces
all **418** certified tradeoffs over **38^7** routes using **6,048** pair visits
plus **266** input-row scans, and reuses unaffected subtrees after factor edits.
These are exact retained-domain and work-count results, with no new model call
or claim of improved future accuracy.

- [Joint architecture, scope and worked reasoning](docs/live-incremental/JOINT-DECISION-PROGRAM.md)
- [Context-conditioned pure and mixed policies](docs/live-incremental/JOINT-DECISION.md)
- [Interacting factor optimizer and incremental search](docs/live-incremental/FACTOR-POLICY.md)
- [Recorded choices, execution and original continuations](docs/live-incremental/LIVE-DECISION.md)
- [Current validation and audited-domain reproduction](docs/live-incremental/JOINT-DECISION-VALIDATION.md)
- [Historical evidence and current scientific dependencies](docs/live-incremental/ARCHIVE-REVIEW.md)

```sh
python harness/measure_factor_cascade.py
python harness/joint_decision_examples.py
python harness/test_live_decision.py -v
```
The search layer now retains unexplored regions and complete feasible solutions
across work budgets. Coupled expression programs supply checked exact-rational
bounds; arbitrary pure evaluators retain an exhaustive finite fallback. Source
corrections reopen affected regions, and current receipts distinguish exact
objective value, tied-candidate selection, frontier coverage, and enumeration.
Contingent compilation follows reachable states, policy-cap changes preserve
revalidated incumbents, and observed branches can settle resource reservations
at different actual consumptions.

- [Retained search, checked bounds, retraction, and proof scope](docs/live-incremental/RESIDUAL-SEARCH.md)
- [Measured examples, HF evidence reuse, and qualification bundle](out/residual-search/README.md)

- [Compiled context, obligations and live selection](docs/live-incremental/CONTEXT-COMPILER.md)
- [Contingent frontiers and objective-independent reuse](docs/live-incremental/CONTINGENT-FRONTIER.md)
- [Rational randomized policies and recorded draws](docs/live-incremental/CONTINGENT-MIXTURE.md)
- [Bound model requests and output-token reservation](docs/live-incremental/GENERATION-BINDING.md)
- [Delta persistence, recovery and measured storage costs](docs/live-incremental/JOURNAL-STORAGE.md)
- [Prior compositional validation](docs/live-incremental/COMPOSITIONAL-VALIDATION.md)

```sh
python harness/compositional_examples.py
python harness/test_live_generation.py -v
```

- [Reactive architecture and comprehensive scope](REACTIVE-CONTEXT-POLICY.md)
- [Live source, knowledge and delivery API](docs/live-incremental/LIVE-KNOWLEDGE.md)
- [Contingent policy and information-state API](docs/live-incremental/CONTINGENT-POLICY.md)
- [Change algebra and maintained relational operators](docs/live-incremental/CHANGE-ALGEBRA.md)
- [Execution and general subscription protocol](docs/live-incremental/REACTIVE-EXECUTION.md)
- [Integrated validation and scope](docs/live-incremental/REACTIVE-VALIDATION.md)

```sh
python harness/reactive_examples.py
python harness/test_reactive_integration.py -v
```

[LIVE-INCREMENTAL.md](LIVE-INCREMENTAL.md) integrates the architecture for a
Live Incremental Context Engine and Live Incremental Policy framework: two
typed views over one versioned dependency runtime, with explicit retractions,
policy validity, resource accounting, and effect boundaries.

- [General runtime and coupled policy API](docs/live-incremental/GENERAL-RUNTIME.md)
- [Cross-domain examples and measured repair](docs/live-incremental/EXAMPLES.md)
- [Implementation scope and migration](docs/live-incremental/INTEGRATION.md)
- [Original positive-rule reference](docs/live-incremental/REFERENCE.md)
- [Machine-readable acceptance contract](tasks/LIVE_INCREMENTAL_CONTRACT.json)
- [General runtime validation](docs/live-incremental/GENERAL-VALIDATION.md)

The underlying shared runtime records dynamic reads, absence and query membership;
repairs demanded computations; distinguishes value reuse from evidence renewal;
persists replayable branch histories; and synthesizes exact finite coupled
policies. Its adapters reuse the existing positive-rule and selective-policy
engines. A generic Lean trace theorem establishes checked reuse for pure adaptive
programs. Python refinement, external authority and remote effects remain scoped
separately. Existing inference experiments retain their original semantics.

```sh
python harness/incremental_examples.py
python harness/test_incremental_system.py -v
```

## Completed Hugging Face campaign — 2026-12-06

The complete four-cohort Qwen campaign and both Nemotron capability runs are
recovered, validated and scored. The exact original outputs and immutable
scorers are retained for offline reproduction. No new inference was needed
to finish the results.

**The frozen MATH routing result selects the strong model directly.**
Nemotron scored **454/500 (90.8%)** overall and **237/250 (94.8%)** on the
odd-index evaluation subset. The exact search checked the declared
**114,415,582,592** subject routes using **21,470** prefix expansions.
The cheapest route satisfying the frozen development constraints is
`strong_only` for all seven subjects. Neither the 80% nor 90% token-budget
query is feasible at the required development coverage. These are complete
results, including the unsuccessful routing hypotheses.

The smaller-model frozen stack also has an exploratory positive result:
Qwen 1.7B scores **164/250 versus 151/250** for its training-selected comparison
member, with **27.5% fewer solution tokens**. That internal holdout reuses the
benchmark and does not establish fresh external generalization.

- [Completed campaign, decisions, costs and reproduction](out/value/hf-completion/README.md)
- [Primary Nemotron result and batch-divergence control](out/value/nemotron-primary-v1/README.md)
- [Finite cascade search and frozen selection](out/value/math-gpu-cascade/README.md)
- [Learned escalation results, including its regression](out/value/math-gpu-paired/README.md)
- [Execute the audited frozen selection](harness/FROZEN-CASCADE.md)
- [Actual inference, persistent observation reuse and policy edits](harness/LIVE-INFERENCE.md)

The current checkout verifies the original campaign through its exact reviewed
source cut, while checking every scientific dependency against current bytes:

```sh
python out/value/hf-completion/reproduce_scoring.py --verify-only
python harness/verify_hf_reviewed_cut.py --audit
```

The original manifest, verifier, raw artifacts and scientific results remain
unchanged. The [archive boundary](docs/live-incremental/ARCHIVE-REVIEW.md) explains
which source files are historical and which must still match in this checkout.

With `PYTHONPATH=harness`:

```python
# Existing lazy Action callbacks provide model observations under declared caps.
from frozen_cascade import FrozenCascade

route = FrozenCascade("out/value/math-gpu-cascade", "match-strong-calibration")
assert route.policy_for("Algebra").mode == "strong_only"
# receipt = route.decide("Algebra", small_actions, strong_action)
```

The policy loader audits the saved selection and complete certificate once,
then executes an immutable in-memory snapshot through the shared budgeted
runtime. It performs no artifact I/O per prediction. Reload is explicit and
re-audited. Existing context, knowledge, change algebra and reactive execution
remain the general live runtime. The inference-specific cache provides
separately scoped reuse of model observations for the budgeted solver.

All four Qwen populations are complete. Scientific controls are reported
separately: Qwen 4B fails two single-question replay checks, and Nemotron's four
batch-size comparisons differ at the token level while preserving equivalent
final answers. The full claim ledger retains these limits. Exact finite
optimization and cached replay do not make the underlying model universally
deterministic or establish a state-of-the-art result.

## Historical CPU MATH evidence and bounded policies — 2026-12-05

The original primary MATH-500 corpus is recovered and independently reproduced:
all 500 generated examples, the original 250-question holdout, exact source
shards and an offline immutable scorer snapshot. The original override scored
55.6% against the strongest observed comparison method's 59.2%; the loss is
retained. The new selective-policy replay also declines to certify a policy
at its declared 10% conditional-error target.

- [Readable report and exportable figures](out/value/reports/prlm_math_report.html)
- [Primary results and exact reproduction](out/value/math-primary-cpu/README.md)
- [Full 18-policy selective replay](out/value/math-primary-cpu-selective/README.md)
- [Reusable decision-policy interface](DECISION-POLICIES.md)
- [Machine-checked resource bounds and scope](lean/BUDGET-CORRESPONDENCE.md)
- [Hugging Face execution receipts and continuation](out/value/hf/README.md)

The first GPU attempt was interrupted by credit exhaustion. Its dated
[initial receipts](out/value/hf/README.md) remain intact. The completed
continuation and its independently recovered artifacts are documented in the
current campaign section above; CPU and GPU observations remain separate.

```sh
# Verify the historical data and exact archived source without model downloads.
python harness/reproduce_math_snapshot.py --verify-only
# Recompute the original result in the pinned scoring environment.
python -m pip install -r out/value/math-primary-cpu/requirements-scoring.txt
python harness/reproduce_math_snapshot.py
# Audit all 4,500 selective decisions without running a model.
python out/value/math-primary-cpu-selective/verify_receipts.py
```

The repository keeps mathematical proofs, empirical observations, statistical
assumptions, and incomplete work explicit. See [CLAIMS.md](CLAIMS.md).

- `SPEC.md`: the definitions, the hypergraph form, what is proved, the
  contract, the alternative constructions, the decompiling hypothesis.
- `CLAIMS.md`: every claim with its verdict (VERIFIED, CORRECTED, REFUTED,
  UNMEASURED) and its receipt.
- `lean/`: Lean 4.19.0 package. `Prlm/Core.lean` holds the definitions and
  proofs; `Main.lean` is the executable that replays recorded decoding
  steps through those same definitions; `Prlm/Skip.lean` proves draft acceptance for forward skipping;
  `Prlm/Sparse.lean` proves exact sparse reweighting (`best_split`);
  `Prlm/Loop.lean` proves the search loop's archive and scope rules;
  `Prlm/Fix.lean` proves what a certified stop means; `Prlm/Struct.lean`
  proves minimal preference updates, composition and reversible rendering;
  `Prlm/AlgoSearch.lean` is copied
  unchanged from software-redundant-compute-expands PR 7 (Pareto archive,
  Chebyshev weights). `check.sh` is the cold gate.
- `tasks/`: the frozen tasks (`make_tasks.py` builds `tasks.json`) and the
  contract, both logged before any axis or decoder code existed.
- `harness/`: model wrapper, axes, decoders, the contract run (`run.py`),
  the post-hoc adaptive-weight study (`adapt.py`), the forward-skipping
  test (`skip.py`, contract `tasks/SKIP_CONTRACT.json`), sparse reweighting
  (`reweight.py`) and n-gram drafting (`skip2.py`), both under
  `tasks/IMPROVE_CONTRACT.json`, and `report.py`, which
  rebuilds every number from the log.
- `harness/models.py`, `harness/multi.py`: six models through one adapter surface
  (contract `tasks/MULTI_CONTRACT.json`). `harness/arch.py`, `harness/archrun.py`:
  architecture as a parameter, ten families, random and trained weights
  (`tasks/ARCH_CONTRACT.json`). `harness/density.py`: density computed from
  each weight change and the Pareto front over 243 changes
  (`tasks/DENSITY_CONTRACT.json`). `harness/multireport.py` writes
  `out/REPORT-multi.md` from the log; `out/multi-int8-t3.jsonl` is the int8
  task run's own hash-chained log (`out/REPORT-int8-t3.md`).
- `harness/loop.py`: the self-improving, scope-solving Pareto search
  (`tasks/LOOP_CONTRACT.json`, proofs in `lean/Prlm/Loop.lean`).
- `harness/fixpoint.py` and `harness/fixladder.py`: the same loop run to a
  certified fixed point, at exact resolution (refuted) and then one
  resolution at a time (`tasks/FIXPOINT_CONTRACT.json`,
  `tasks/FIXPOINT_AMEND_1.json` to `tasks/FIXPOINT_AMEND_3.json`, proofs in
  `lean/Prlm/Fix.lean`).
- `harness/structure.py`: output structure (essay, song, steps, demo,
  table) as a certified pick on GPT-2, with revealed-preference updates,
  reversible rendering and decomposed editing (`tasks/STRUCT_CONTRACT.json`
  and its two amendments, proofs in `lean/Prlm/Struct.lean`).
- `tests/`: a 3-step fixture of recorded GPT-2 steps and a tampered copy;
  CI (`.github/workflows/check.yml`) runs the cold gate, replays the
  fixture (must pass), the tampered copy (must fail) and checks the log chain.
- `out/log.jsonl`: the hash-chained, append-only log of every input,
  output and measurement. `out/REPORT.md` is generated from it.

## Rerun

```
# model files (GPT-2 small LM head, ONNX; tokenizer pinned by sha256)
#   gpt2-lm-head-10.onnx from onnx/models, encoder.json and vocab.bpe
#   into $PRLM_MODELS (default /tmp/claude-0/models)
pip install onnxruntime numpy tiktoken onnx
bash lean/check.sh                          # cold build + hygiene gate
cp lean/.lake/build/bin/prlm /tmp/claude-0/prlm
cd harness
PRLM_LOG=../out/rerun.jsonl python3 run.py declare t1 t2 t3 repro alt sweep replay
python3 adapt.py
python3 skip.py && python3 skip.py origin
python3 reweight.py && python3 skip2.py
# more models and architectures (T5 files from the onnx/models zoo and
# Google's t5-data bucket; int8 made with onnxruntime.quantization; jax for training)
python3 multi.py run
python3 archrun.py run <arch contract record id>
python3 density.py <density contract record id>
python3 multireport.py
python3 loop.py <loop contract record id>
python3 -c "import pickle,density as D;from common import Model;pickle.dump(D.record_steps(Model(4)),open('/tmp/claude-0/steps_t3.pkl','wb'))"
python3 fixpoint.py <fixpoint contract record id>      # exact resolution
python3 fixladder.py <amendment 2 record id> rerun    # resolution ladder; resumes from
                                    # checkpoints after a restart (LADDER_CKPT_DIR, default
                                    # prlm-ckpt next to the repo); LADDER_GAMED_STOP=1
                                    # stops the gamed control as amendment 3 describes
python3 structure.py <struct contract record id>
python3 structure.py gated <amendment 1 record id>
python3 structure.py dup <amendment 2 record id>
python3 report.py
```

The record sha256s in the log name the exact inputs; a rerun on another
machine is a new log, compared record by record.
