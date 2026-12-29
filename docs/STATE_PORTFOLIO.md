# Causal factorized state inference

Ordinary admission chooses a single coordinate state. This branch instead
admits a bounded family of **realized** atlas states and integrates their
predictions with causal evidence. A state is not accepted because it won a
small guard split. All candidate activation/residual states pass the existing
integer atlas and backend structural checks, and each produces a normalized
conditional predictive distribution. This does not certify the safety or
calibration of an arbitrary interpolation in activation space.

## One family of conditional computation worlds

At a token boundary expert i has a computational state c, a readout
temperature t, a memory kernel m, and a mixing coordinate s. Define its
distribution as

    P_i(y | h) = (1-s_i) N_(c,t)(y | h) + s_i M_m(y | h).

Here N is evaluated using actual pretrained operators. M is constructed from
revealed tokens only: empirical unigram, exponentially recency-weighted
unigram, suffix-matching/backoff, or associative retrieval with causal
pre-readout neural feature similarity. The mixture stays positive because
s < 1 and N has strictly positive probability. No pretrained weights change.

Instead of storing an expert by vocabulary matrix, sum posterior masses
by neural and memory factors:

    A_j = sum_{i: neural(i)=j} w_i (1-s_i)
    B_k = sum_{i: memory(i)=k} w_i s_i
    P = sum_j A_j N_j + sum_k B_k M_k.

This is algebraic distribution marginalization, not an approximation to
interpolation of network weights. Complexity is O(E+(N+M)V) instead of O(EV)
for E leaves and vocabulary V. The reference implementation checks
normalization and independently verifies target probability against the
unfactorized leaf calculation. Actual neural alternatives reuse a fixed
causal cut from one frozen model invocation and recompute its late suffix;
readout temperatures are probabilities derived from the same logits.

## Sum-product and max-product over the same state graph

Let pi be a strictly positive prior and a in [0,1) the reset share. The
transition is T_ij=(1-a) 1[i=j]+a*pi_j. Prediction uses the current
posterior w; only after a real token y is revealed does the filter compute

    Z = sum_i w_i P_i(y)
    w'_i = (1-a)*w_i P_i(y)/Z + a*pi_i.

For the first prediction of a measured window, initial mass is the evidence
posterior before that window. This is a sum over all state paths, not
sampling or choosing the hindsight best state. Since each path contributes
a nonnegative summand to the marginal probability of the observed tokens,
the cumulative negative log likelihood is at most the negative log joint
probability of **every** path. For a fixed expert i over T tokens,

    L_portfolio <= L_i - log(w_initial_i) - (T-1) log(1-a).

For a=0 the second term vanishes. This is cumulative log-loss regret with an
explicit prior penalty, not pointwise superiority or a guarantee that the
family contains a good expert. The max-product twin computes the highest
joint path mass in linear time per token: the stay contribution has transition
probability 1-a+a*pi_i, and the restart contribution is the previous maximum
times a*pi_i. A restart from the same state cannot exceed the stay term, so the
max over all predecessor states is exact. Every scoring window records both
the fixed-path lower envelope and the max-product slack.

The algebraic argument assumes exact real arithmetic. This implementation
uses deterministic ordered numerical calculations in float64 and checks bounds
to explicit tolerance; it is not a floating-point proof or a cross-hardware
bitwise guarantee. An exhaustive two-state four-token test independently sums
and maximizes all 16 paths for both static and switching priors.

## Execution contract

Predict and reveal are separate transactions. A failed or cancelled prediction
does not alter evidence. Generation acquires evidence only from the supplied
observed prefix, not from self-generated guesses. Its reference loop executes
the actual pretrained computation again for each next token, and is not a
KV-cache-optimized online server. In teacher-forced measurement, actual future
logit rows are never indexed before the corresponding prediction boundary,
with prefix consistency validated numerically on each checkpoint. This
benchmark does not establish bitwise equality across different kernel shapes.

## Independent qualification

The benchmark uses the immutable WikiText-2 validation and test parquet files
at revision b08601e04326c79dfdd32d625aee71d232d685c3. One global configuration
is selected by aggregate loss on four validation rows per model, from six
predeclared candidates. Eight held-out test rows per model exclude all rows
from the two previous PR #34 campaigns. Every row uses the first 128 tokens;
positions 1..63 are revealed evidence, then positions 64..127 are predicted
prequentially. The 11 original methods use the same prefix and test labels;
the gradient/guard split remains 40/64. The new method receives each held-out
label only after prediction. This is teacher-forced online adaptation, not
fixed-state inference through the entire held-out continuation. The cache
baseline also uses prequential token updates, while previously fixed-state
methods do not refit after the guard. Work differs and is recorded, not
asserted equal.

The reference portfolio uses five atlas states around the final layer and
three readout temperatures per state (15 neural factors), four memory sources
and four strengths plus the no-memory leaf: 255 leaves. A single cold cut
plus four late suffixes is charged; the readout-only ablation uses a separately
measured single cold cut. The neural-only ablation uses all neural factors
without memory. The result records every model/window, baseline loss, prior,
per-leaf losses, posterior and max-product path accounting. The audit verifies
configuration selection, disjoint rows, artifact hashes, counts, rounded loss
sums and reported numerical inequalities. It does not rerun model inference.

The selected configuration, model identities and numerical results are in
the published manifest and per-model evidence. Consult them rather than
infer a universal performance or quality claim from this architecture.

## Reproduce

With the pinned model assets, validation/test parquet files, and the
environment specified in PRETRAINED_ADAPTATION.md, run:

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python harness/measure_state_portfolio.py --model-dir /tmp/models --validation /tmp/validation.parquet --test /tmp/test.parquet --output /tmp/PORTFOLIO.json --dev-windows 4 --test-windows 8
    python harness/verify_state_portfolio.py --pack /tmp/PORTFOLIO.json
    python harness/test_state_portfolio.py
    python harness/test_pretrained_portfolio.py
    python harness/test_state_portfolio_results.py

The added Pythia-410M checkpoint uses revision
9879c9b5f8bea9051dcb0e68dff21493d67e9d4f. Asset hashes are recorded in the
manifest. Downloading assets and auditing an archived numerical record are
distinct from independently replaying all inference.

## Remaining limitations

There is no theorem that this portfolio dominates all alternatives, no
independently designed external task benchmark, no compute-matched reproduction
of every published TTT or adaptation method, no accelerator or long-context
server qualification, and no certified numerical enclosure of arbitrary
pretrained operators. A portfolio bound certifies evidence accounting and
retrospective path regret, not verifier correctness or future prediction
quality. Offline training of state directions and architecture-wide retention
across arbitrary token transitions remain further work.

## Causal analytic residual factor

A second candidate family uses a bounded kernel ridge projection over
revealed residuals. A normalized actual hidden feature x has kernel
K(x,z)=exp(b(<x,z>-1)); a positive ridge makes the Gram system positive
definite in exact arithmetic. After an external token y is revealed,
form the bounded surprisal-weighted residual

    R_j = min(8,-log(p_j[y_j])) (onehot(y_j)-p_j).

For the next query, the readout correction is

    d(x) = k(x,X) (K(X,X)+ridge I)^(-1) R.

The conditional factor is proportional to p(x) exp(clip(g*d(x),-6,6)).
The three gains are declared before evaluation. This is the solution of a
regularized squared residual subproblem, not closed-form minimization of
the final model's cross entropy. No dense learned weight matrix, backward
pass, or neural reexecution per gain is required. The Gram Cholesky factor
is extended with its Schur complement on reveal and rebuilt after capacity
eviction. Tests compare the incremental factor and correction with a fresh
direct Gram solve. Posterior and readout correction never learn from
unrevealed or self-generated labels. Projection factors join the same
conditional-distribution portfolio rather than a separate decision engine.

The exploratory projection campaign uses four new rows per model on the
three smaller checkpoints, excluding both prior PR #34 campaigns **and**
the preceding portfolio test rows. Its four candidate prior settings are
selected on the separate validation split, then compared to the original
11 methods plus the no-projection readout portfolio and neural-only
projection ablation. Wall times include concurrent jobs and are not isolated.

## Admitted fitted-proposal family

LoRA and soft-prompt fits are actual two-step frozen-base optimizers, not
reimplemented as claims about tiny coordinate states. Their admitted
predictive distributions can occupy two additional factors, with immutable
fit/guard provenance and without any base-weight mutation. They fit using
an already observed prefix, so **their predictions are not retrospectively
scored in the prefix**. The common portfolio initializes its prior at the
observed cut and starts evidence updates only with subsequently revealed
targets. This extends the same path bound to the unmixed fitted proposals,
including their exact held-out predictions, with the explicitly charged
prior penalty. Their learned state is larger than the small integer atlas,
and the implementation deliberately does not conflate these backends.

The third exploratory campaign compares this family on four further new
rows on each smaller checkpoint. It selects one of three explicit factor
prior vectors using validation only. Its raw records retain the 104 leaf
losses and evidence weights, and independently compare the unmixed LoRA
and soft-prompt leaf losses to the corresponding baseline. The fitted
portfolio charges the actual proposal fitting forward/backward passes.
It is a stronger inclusive candidate family, not a proof of quality or
compute dominance.

## Finite verified program search

The same normalized predictive factors can rank paths in a finite token
trie. Best-first priority is cumulative negative log probability; extending
a prefix can never increase its probability. Thus the first accepted
terminal is the highest-probability accepted member of the declared finite
language under that predictor and deterministic tie order. If either work
budget ends first the result is incomplete, not unsatisfiable. Exhausted
means every candidate in the finite language was checked; nothing follows
about a larger language.

The actual pretrained diagnostic asks each of the three smaller checkpoints
to rank six single-token option labels for six candidate arithmetic programs.
An independent interpreter checks equivalence over the entire 49-input
integer domain [-3,3]^2. All 18 complete searches accept a correct expression
within six checks. This only demonstrates bounded, externally verified
selection in a finite candidate language, not arbitrary program synthesis,
arbitrary proof-assistant integration, or superiority of the model ranking.
The test report explicitly keeps the per-budget ranking comparison.

## Recorded findings

All 32 primary model/window pairs completed, including the two final 410M
windows resumed after a concurrent workspace memory kill. The saved validation
configuration and exact row order were checked before resuming, and the
checkpoint hashes were rechecked. The 12 projection and 12 fitted-proposal
model/window pairs completed on separate test rows. Total: 56 windows,
3,584 held-out targets across the campaigns for methods present in all of
them; tokenizers differ and method families are not identical across
campaigns. The actual four-model primary selected the static-share setting
a=0. Nonzero switching is tested against explicit finite path enumeration;
it is not the winning validation configuration in this evaluation.

Mean test NLL (lower is better):

| Campaign / model | Frozen | New full method | Best existing original comparator |
|---|---:|---:|---:|
| Primary Pythia-70M | 4.22294 | 4.19862 | 4.17699 LoRA |
| Primary SmolLM2-135M | 3.03424 | 3.03511 | 3.03343 LoRA |
| Primary GPT-2 | 3.55105 | 3.54947 | 3.54597 LoRA |
| Primary Pythia-410M | 3.18756 | 3.19322 | 3.18204 soft prompt |
| Projection Pythia-70M | 3.92947 | 3.89677 | 3.88874 LoRA |
| Projection SmolLM2-135M | 2.78116 | 2.73714 | 2.77259 LoRA |
| Projection GPT-2 | 3.31355 | 3.28132 | 3.28193 soft prompt |
| Admitted Pythia-70M | 3.81153 | 3.81322 | 3.80291 profiled joint |
| Admitted SmolLM2-135M | 2.72919 | 2.73453 | 2.72902 LoRA |
| Admitted GPT-2 | 3.34254 | 3.32742 | 3.31348 temperature |

The projection readout-only ablation for SmolLM2 is 2.74136. The exact
enumeration of all 4^4 paired-window bootstrap resamples comparing the
projection to the best alternative including ablations gives approximate
95% delta intervals (projection minus comparator): Pythia [-.06610,.08567],
SmolLM2 [-.00952,.00107], GPT-2 [-.06205,.04261]. These very small exploratory
cohorts do not establish statistical superiority. The fitted-portfolio
regret bounds hold, but neither its quality nor work dominates the
original baselines. The primary full portfolio is slower than the smaller
readout portfolio; its added neural states are not justified by this quality
sample alone. All per-window evidence remains available.

The fitted-proposal baseline NLL uses the original float32 cross-entropy
implementation. The portfolio's identical logits are evaluated using float64
log probabilities. Independent replay of all 24 fitted proposal realizations
recomputes each float32 baseline exactly and its float64 log probability
to within 1e-8 nats of the recorded unmixed factor. It explicitly retains
the small approximately .0004-.0006 nats per 64-token float32/float64
difference instead of relaxing the comparisons. This numerical evidence
is in ADMITTED_REPLAY.json.

The isolated factorization diagnostic separately measures all four actual
checkpoints, three boundaries (32,64,128 tokens), five alternating paired
timings per boundary, and an explicit 255-leaf vocabulary matrix versus
the same factorized prediction. Speedups span 31.98–41.24x, vocabulary
matrix storage ratio is 255/19 = 13.42, and maximum absolute probability
difference is 6.67e-16. This measures the mixture calculation only, not
model inference or end-to-end adaptation. The factorized path includes
validation and transaction handling, while explicit materialization
uses already-valid input factors. Full observations are recorded in
PORTFOLIO_FACTORIZATION.json.

## Full reproduction commands

In addition to the initial pinned environment:

    python harness/fetch_state_portfolio.py --model-dir /tmp/models --validation /tmp/validation.parquet --test /tmp/test.parquet
    python harness/measure_state_portfolio.py --model-dir /tmp/models --validation /tmp/validation.parquet --test /tmp/test.parquet --output /tmp/PORTFOLIO.json
    python harness/measure_causal_projection.py --model-dir /tmp/models --validation /tmp/validation.parquet --test /tmp/test.parquet --prior-campaign /tmp/PORTFOLIO.json --output /tmp/PROJECTION.json --models pythia-70m SmolLM2-135M gpt2
    python harness/measure_admitted_portfolio.py --model-dir /tmp/models --validation /tmp/validation.parquet --test /tmp/test.parquet --prior-campaign /tmp/PORTFOLIO.json --projection-campaign /tmp/PROJECTION.json --output /tmp/ADMITTED.json --models pythia-70m SmolLM2-135M gpt2
    python harness/verify_state_portfolio.py --pack /tmp/PORTFOLIO.json
    python harness/verify_state_portfolio.py --pack /tmp/PROJECTION.json --prefix PROJECTION
    python harness/replay_admitted_factors.py --model-dir /tmp/models --output /tmp/ADMITTED_REPLAY.json
    python harness/measure_portfolio_factorization.py --model-dir /tmp/models --output /tmp/PORTFOLIO_FACTORIZATION.json
    python harness/measure_verified_portfolio.py --model-dir /tmp/models --models pythia-70m SmolLM2-135M gpt2 --output /tmp/VERIFIED_PORTFOLIO.json

Pack an admitted result before replay (the replay binds to the packed
manifest), then verify the admitted artifact with the replay file beside
that manifest. The --resume flag on the primary benchmark requires
completed validation and validates the immutable run contract and saved
row ordering before recomputing only the missing rows. Concurrent
measurements in the three quality campaigns are not used for isolated
latency claims. The factorization diagnostic ran after the quality jobs.

## Corpus-conditioned sparse evidence fields

Each local or corpus expert is a dense anchor and a nonnegative sparse
correction. Hierarchical Witten–Bell continuation distributions recursively
back off through all supported suffixes. Their likelihood ratios against
the training unigram can multiply frozen neural predictions exactly in
the same sparse representation: outside the finite support the ratio is
constant, so no full expert-by-vocabulary matrix is necessary. The exact
reverse suffix index excludes cross-row continuations, and caches shared
suffix ranges instead of replicating full-context count tables. The same
predict/reveal boundary updates document recurrence, surprise, expected
counts and the mixture posterior. Float64 neural probabilities are floored
at 1e-250 and renormalized to accommodate actual extreme checkpoint logits.

This is a separate data regime: it uses the full official WikiText-2
training split and 24 training rows to estimate model/domain probability
ratios; no test rows are indexed. The benchmark includes corpus-only
hierarchical backoff, neural-only, document-only, and matched-corpus
mixture controls. Each group selects its mixture prior and update mode
using disjoint validation fitting and selection subsets. All test rows
exclude prior reported portfolio and deep-reconfiguration campaign rows.
The training index is additional persistent memory, its construction is
an offline cost, and the experiment is not a general pretrained-only
comparison or a cross-domain result. Shared computation time is charged
to every field ablation; it is not a minimal independent timing per group.

    python harness/fetch_state_portfolio.py --model-dir /tmp/models --train /tmp/train.parquet --validation /tmp/validation.parquet --test /tmp/test.parquet
    python harness/measure_corpus_field.py --model-dir /tmp/models --train /tmp/train.parquet --validation /tmp/validation.parquet --test /tmp/test.parquet --output /tmp/CORPUS_FIELD.json
    python harness/verify_corpus_field.py /tmp/CORPUS_FIELD.json

The audit checks the archived selection, split and rounded token losses.
Model outputs require independent replay. Paired row-level sign-flip and
Holm-adjusted probabilities are descriptive diagnostics, relying on
exchangeability of row differences; nearby rows may not be independent.

Dense activation paths and sparse factors now call one log-domain
sum-product transition. A static mixture is its non-adaptive case,
ordinary Bayes has zero reset share, and fixed share is the same rank-one
transition already used for computed state paths. The confirmation command
replays archived field scores against the common transition at 1e-8
summed-NLL tolerance and checks rounded token NLLs and top-1 counts:

    python harness/confirm_corpus_field.py --primary /tmp/CORPUS_FIELD.json --model-dir /tmp/models --train /tmp/train.parquet --test /tmp/test.parquet --output /tmp/CORPUS_CONFIRM.json --models pythia-70m SmolLM2-135M gpt2

The live `corpus_runtime.Runtime` adapter uses the actual decoder's
conditional logits with immutable weights, transactional predict/cancel/
external reveal and deterministic generation. Generated tokens extend the
visible context for the neural and training-corpus conditional queries,
but do not update the evidence posterior, external-token counts, expected
counts, or observed suffix transitions. A new external observation after
generation starts a new contiguous observed segment; no fabricated
transition can enter the local observed suffix store. This is a reference
prefix-replay runtime, not an optimized KV cache server.

## Correlated product-state computation

A flattened portfolio can only stay in its current leaf or reset the whole
leaf. Instead let the latent state be a Cartesian product of arbitrary
axes, e.g. neural activation program, residual adaptation, and evidence
coordinate. For axis a use the stochastic transition

    T_a(i,j) = (1-r_a) 1[i=j] + r_a pi_a(j).

The full transition is the Kronecker product of these operators. A
correlated posterior over all leaves is retained; it is not approximated
as independent marginals. The rank-one form allows an exact update along
each axis by a log-domain marginalization and broadcast. Work is linear
in the number of joint states times the number of axes, not quadratic
in joint states. The product kernel tests against the explicit dense
transition matrix on a three-axis system, including non-product priors.

At prediction time each neural-world coordinate is an actual realized
pretrained conditional: frozen, antithetic nonlinear modifications across
every activation layer, or causal analytic residual solves at two gains.
For each world, each sparse local/corpus field defines a normalized
conditional. The joint posterior is fitted on calibration-only likelihoods
with a strictly positive anchor distribution and Dirichlet-style
pseudocount regularization, then the transition configuration is selected
on separate validation rows. Both a factorized prior and a correlated
prior are compared. Same-world flat-reset and Bayesian controls isolate
the value of the axis transition. The frozen corpus field and matched
corpus controls isolate the incremental value of actually reconfigured
neural worlds.

The static-path cumulative regret is bounded by the initial path prior
penalty plus the no-reset penalty summed over all axes. An additional
meta posterior admits complete predictive algorithms as emissions and
has the same additive regret bound relative to each causal child.
Neither theorem guarantees strict dominance on every task.

Finally, normalized world factors admit a lazy exact-argmax certificate.
After evaluating worlds of total mass 1-epsilon, every unevaluated
world can add at most epsilon to any token. If the largest known token's
partial score exceeds the runner-up by more than epsilon (plus numerical
margin), its argmax is unchanged by *any* completion. The actual
joint benchmark records the number of world evaluations this certificate
would require and independently compares the decision with the full
mixture. The archived measurement realizes all worlds in advance, so
this is an operation-count potential, not a demonstrated end-to-end
latency reduction. Observed labels still require exact likelihoods to
update the full posterior; speculative generation can exploit omission.

    python harness/measure_joint_computation.py --primary /tmp/CORPUS_FIELD.json --model-dir /tmp/models --train /tmp/train.parquet --validation /tmp/validation.parquet --test /tmp/test.parquet --output /tmp/JOINT_COMPUTATION.json --models pythia-70m SmolLM2-135M gpt2

This campaign uses a different, shorter test-document length band than
the primary and reserve corpus campaigns; the scored token window remains
128 tokens, with the same 64-token scored suffix. Compute cost is shared
and reported as such; the five-world system does not claim equal latency
to the frozen single-world control.

### Observed-prefix deep response solve

A separate forward-only proposal mechanism computes actual antithetic
logit responses for early, middle and late activation strata on the
observed fit prefix. The resulting linear response surrogate has a convex
regularized softmax objective. Its exact projected Hessian is a small
K x K covariance-plus-ridge matrix; deterministic Newton proposals use
box clipping and a decreasing-objective line search. Each quantized
candidate is then executed through the **actual** deep decoder and must
win the independent observed guard to be admitted. Surrogate error
cannot masquerade as an actual improvement. A fitted state is not
retroactively evaluated on its fitting prefix: all predictions before
the evidence cut remain the original frozen predictions. In the
fitted-field mixture, the same causal evidence system supplies the next
prediction after the cut.

    python harness/measure_response_fit.py --primary /tmp/CORPUS_FIELD.json --joint /tmp/JOINT_COMPUTATION.json --model-dir /tmp/models --train /tmp/train.parquet --test /tmp/test.parquet --output /tmp/RESPONSE_FIT.json --models pythia-70m SmolLM2-135M gpt2

This is a deterministic surrogate-based proposal followed by actual
guarded admission, not an exact solution of arbitrary nonlinear
pretrained computation. It does not guarantee future held-out gain.

### Measured outcome (actual immutable pretrained checkpoints)

Primary corpus-enabled campaign: 24 distinct model/windows, 1536 scored
tokens, 23 methods/configurations per checkpoint. Mean NLL:

| Checkpoint | Frozen | Matched corpus mixture | Full evidence field |
|---|---:|---:|---:|
| Pythia-70M | 4.44780 | 4.04094 | 3.93955 |
| SmolLM2-135M | 3.35347 | 3.04723 | 3.02310 |
| GPT-2 | 3.66009 | 3.37229 | 3.30256 |

All three aggregate ranks are first in this measured matrix. The
corpus-matched advantage is not individually significant after Holm
correction on eight windows per checkpoint (adjusted p = 0.082, 0.227,
0.082). The result is not a proof of pretrained-only dominance.

Independent joint campaign: 12 new model/windows, 768 scored tokens.
Mean NLL for the strongest frozen field vs the nested posterior:

| Checkpoint | Frozen field | Nested posterior |
|---|---:|---:|
| Pythia-70M | 4.12052 | 4.12075 |
| SmolLM2-135M | 3.09949 | 3.09283 |
| GPT-2 | 3.34199 | 3.33102 |

The joint-only product state lags the frozen field on all three;
the nested posterior ranks first in two and very narrowly loses one.
The exact decision certificate reproduces all 768 full-mixture argmax
decisions, with early omission in 645 cases. Across these decisions
2,389 of 3,840 world evaluations are needed by the certificate,
a potential 37.8% reduction in world evaluations, not an observed
end-to-end speedup.

The separate 12-window response-fit campaign gives a negligible
admitted-field win on Pythia and slightly worse results on SmolLM2 and
GPT-2 versus their calibrated frozen fields. The actual fitted program
is admissible on observed guard but is not established as a generally
better predictor. These negative results are deliberately archived.

The no-recalibration confirmation then covers every one of the ten
remaining eligible long test rows. In the combined 18-row per model
campaign (54 model/windows; 3,456 scored tokens), the full field has
the lowest aggregate NLL among all ten common methods/configurations
on each checkpoint. Compared with the closest corpus-matched control:

| Checkpoint | Matched corpus | Full field | Per-row wins | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Pythia-70M | 4.06421 | 3.96986 | 15/18 | 0.000198 |
| SmolLM2-135M | 3.12461 | 3.10292 | 11/18 | 0.086651 |
| GPT-2 | 3.51386 | 3.44830 | 14/18 | 0.001076 |

Averaging the three checkpoint differences within each document, rather
than treating checkpoint copies as independent documents, gives mean
NLL advantage 0.060538, Holm-adjusted exact sign-flip p = 0.001209.
This is convincing evidence in the declared matched corpus regime,
subject to the exchangeability and document-dependence caveats, not
universal significance across architectures or domains. All 120
original model-field windows replay against the shared log transition
within 5.7e-14 summed NLL and matching rounded token scores. The
confirmation worker was restarted following memory pressure; wall times
are not isolated and are not used as a speed result.

### Actual lazy generation timing

The lazy world decision was also timed using real decoder invocations
on the same generated-prefix boundary as full five-world execution.
The two timing orders were alternated, with two paired trials on each
of four prompts per actual checkpoint. All 24 physical executions
produce the identical full-mixture argmax. Unlike the certificate-only
count, the shared frozen forward for the two analytic worlds is
counted as one physical model invocation.

| Checkpoint | Full calls | Lazy calls | Aggregate timing speedup |
|---|---:|---:|---:|
| Pythia-70M | 24 | 22 | 1.188x |
| SmolLM2-135M | 24 | 22 | 1.143x |
| GPT-2 | 24 | 18 | 1.376x |

Some individual timings lose. This is a CPU, short-context,
same-mixture comparison, with prefill outside the timed region; it
does not establish serving speedup versus the single-world model,
KV-cached serving, or external systems.

    python harness/measure_certified_latency.py --joint /tmp/JOINT_COMPUTATION.json --model-dir /tmp/models --train /tmp/train.parquet --test /tmp/test.parquet --output /tmp/CERTIFIED_LATENCY.json --models pythia-70m SmolLM2-135M gpt2
