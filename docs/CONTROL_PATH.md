# Compiling and inverting a neural control path

A user can ask which changes to activation thresholds and readout weights
produce a desired continuation while leaving other prompts untouched. The
compiler covers the tick domain, follows different generated prefixes after
each split, checks the complete partition and supports inverse queries. A
second solver handles a separate control at each time step. A third combines
the internal control with an unrestricted integer output bias.

## Try it

From the repository root with Python and NumPy, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python harness/train_control_path.py /tmp/head.npz
python harness/steer.py /tmp/head.npz 464,4600,459 --guard 32,14276,1398 --bias 13
python harness/steer.py /tmp/head.npz 464,4600,459 --target '*,13,*'
python harness/test_control_path.py -v
python harness/verify_control_path.py
```

Inputs use original corpus token IDs. Out-of-vocabulary inputs map to the
unknown entry, rendered as null on output. Intervals are inclusive. Multiple
guards are allowed for schedule synthesis. The optional bias query changes
only the first step and requires one guard and the default goal. Divide its
bias numerator by Q² R² for logit units. Results files use compact internal IDs
in paths and witnesses, in sorted training vocabulary order with unknown last.
The first-token summary in PATHS uses original IDs.

On this run the first example starts at [24840, 284, 307]. For the schedule
[368308770, 0, 0] it emits [13, 15, 262] while the guard retains its three
tokens. The adjacent tick 368308769 still starts with 24840. The solver
certifies minimality within the stated integer schedule domain.

## Model and arithmetic

The existing architecture's full and incremental functions can now expose the
last normalized hidden vector. Their default projection is unchanged. Source
hashes used by earlier Session snapshots change, so replay an old session
with the source revision that produced it.

The corpus experiment freezes a randomly initialized A2 backbone. It trains
146,396 parameters on 15,649 within-document next-token examples from 36
training documents. The head has 24 ReLU units over 128 hidden features and
2,924 candidate tokens. Training couples each example's control to the loss
weight for period (original token ID 13). This gives the control an observable
meaning. Held-out prompts supply no targets during fitting. The A2 weights
remain untrained, which limits language quality.

After observing the fixed prefix, round the learned preactivation z, threshold
shift s and the readout matrices W and D to units of 1/Q, with Q = 4096.
Round the output intercept c to units of 1/Q². For the signed tick t and
positive denominator R the score numerator for each candidate is

    R² c + sum_i max(0, R z_i + t s_i) (R W_i + t D_i).

The control can follow a line through many channels and weights at once.
There is no rounding between these integer operations. A conservative range
check protects fixed-width coefficient dots. Polynomial predicates use Python
integers. The lowest candidate ID wins exact ties. The claim starts at the
observed quantized row. A different floating backend can change the row.

## Why coverage holds

1. Split at each activation sign transition. Within a piece, every score
   difference is quadratic in the tick. Subtract one numerator unit from
   the gap against a rival with lower ID to encode ties exactly.
2. Starting at the left winner, find the earliest violated rival inequality.
   A convex gap may dip below zero even with two positive endpoints. Inspect
   its integer minimizer before searching the first loss. For a concave gap
   the endpoint test suffices. Restart at each loss and merge adjacent cells
   with equal output. Refine recursively along the **actual** prefix.
3. The separate checker reads the proposed outputs and calls the source at
   their prefixes. It reconstructs gate pieces and checks signs, interpolates
   score gaps from three branch extrapolations, then checks both endpoints
   and the two integers surrounding each convex vertex. Coverage must be
   contiguous, maximal and complete. Wrong tokens, missing intervals,
   invalid tie ownership and model changes that invalidate winners are refused.
   This is executable verification. No new Lean formalization is claimed.
4. For schedules, refine a prefix's partition by all protected continuations.
   Group equal next tokens, sum their interval lengths and multiply by suffix
   counts. A count of zero establishes infeasibility in that domain. For the
   least L1 edit, keep each group's closest tick then optimize its suffix,
   resolving ties lexicographically. This works because later rows depend
   on the token prefix alone. A control that changes historical KV or
   recurrent state would require including that state in the search key.
   Budget exhaustion raises an error, never a zero answer.
5. For the two-control query, remove the focus token and compile the winning
   nonfocus alternatives for both prompts. On each common gate and winner
   interval, the smallest bias that selects the focus token is a quadratic.
   Each desired outcome imposes either an inclusive lower or exclusive upper
   bias bound. Solve their intersection analytically over integer ticks. Minimize
   absolute internal tick, absolute bias, signed tick, then signed bias. Replay
   each witness directly. Small exhaustive tests check optima and infeasibility.

Rows are cached by generated prefix and share unchanged parent state. Cost can
grow exponentially with horizon and the number of reachable prefixes. A finite
budget is enforced. A pure, fixed source is required throughout a query.

## Results and limitations

The [primary contract](../tasks/CONTROL_PATH.json) precedes fitting. Its
[results](../out/control-path/PATHS.json) cover 35 T1 prompts, 3 generated
tokens and all 2,147,483,649 ticks per prompt. They reduce to 167 maximal
continuation intervals and 234 distinct prefix observations across prompts.
The direct oracle agreed on 1,419 boundary and grid probes and a 2,049-point
grid on the first prompt. For each of the three endpoint/neutral settings,
the following counts use only the first token of each original reference.

| Control | Period emissions | Correct first token out of 35 |
|---|---:|---:|
| -1 | 1 | 1 |
| 0 | 25 | 2 |
| +1 | 32 | 1 |

The period-heavy neutral behavior is a failure for general language quality.
The effect on this axis does not establish improved reasoning or accuracy.

In one single-threaded CPU run for the first prompt, building the path cost
69.7 ms and checking it cost 84.4 ms. Looking up 2,049 continuations cost
0.37 ms. Direct sequential evaluation of the same grid, with previously
cached prefix features, cost 753 ms. These are illustrative local timings
for repeated edits, including Python implementation costs. Compilation has a
substantial upfront cost. A single normal decode has no demonstrated speedup.

The [schedule follow-up](../tasks/CONTROL_PATH_SCHEDULE.json) and subsequent
ablations reuse those prompts. Each pair asks to change the first token
while keeping all three generated tokens on the next prompt fixed. The last
pair wraps to the first. Counts are exploratory and specific to that objective.

| Admitted controls | Feasible pairs out of 35 |
|---|---:|
| One joint tick held across three steps | 14 |
| Independent threshold-only ticks | 2 |
| Independent readout-only ticks | 22 |
| Independent joint ticks | 22 |
| Unbounded period bias alone | 26 |
| Joint internal tick plus period bias | 29 |

[Schedule counts and witnesses](../out/control-path/SCHEDULES.json) use a
domain of (2³¹ + 1)³ possible tick schedules per pair. For this first-token
objective, later ticks can always reset to zero once the first guard token
is preserved. The separate [comparison](../out/control-path/COMPARISON.json)
checks that simplification against every schedule optimum. Two pairs
(operator, socketserver) require the combination among the joint-tick and
bias-only choices. Six remain infeasible. The combined system has extra
degrees of freedom. These data do not isolate a causal advantage from the
activation changes alone.

The verifier retrains and checks every nontiming field, including the checkpoint
digest on Python 3.12.16, NumPy 2.3.5, x86-64. Reproduce with the same numerical
environment. Cross-backend retraining, pretrained models, arbitrary deep
nonlinear edits and a claim of research priority remain outside this evidence.

## Two controls held across entire continuations

For example, run

```sh
python harness/steer.py /tmp/head.npz 464,4600,459 --target '*,13,*' --shared-bias 13
```

The shared query uses one internal tick and one bias held over every generated
step on every prompt. The bias spans ±4 logits in units of 1/(Q² R²).
The solver propagates a disjoint set of strips with quadratic lower and upper
bounds on the bias as a function of the tick. Every split assigns the exact
tie to its rightful candidate. The number of lattice points follows from sums
of squares, first powers and constants over each integer interval. No floating
root search is needed. A failed search budget raises an error. Each returned
witness is replayed by direct neural evaluation. Tests independently enumerate
100 small two-prompt problems, comparing both the count and optimal witness.
There is no independent formal proof of the full strip solver.

The [stricter follow-up](../out/control-path/SURFACE.json) requires a different
first token and the same third token on the focal prompt, while preserving
all three tokens on the adjacent guard prompt. Of 35 pairs, a single internal
tick succeeds on 5, separate internal ticks on 14 and a shared internal tick
plus shared period bias on 11. Seven optimal independent schedules require a
nonzero edit after step one. The shared pair solves two cases (compileall and
pickle) missed by independent internal ticks. The shared surface contains
332306999100971473136624301579960321 possible tick/bias pairs per query.
This describes the search domain. Actual work depends on the number of
reachable prefixes, sign changes and boundary intersections. These additional
comparisons are exploratory and use the same model and prompts.
