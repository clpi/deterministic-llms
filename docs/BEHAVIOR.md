# Switching predictors and resolving program behavior

Choose the interface by the evidence available at prediction time.

| Evidence | Output | Evaluation |
|---|---|---|
| Tokens observed so far | Distribution over the full vocabulary | [Two source panels](../out/switch/RESULTS.md) |
| Method hole and known call structure | Ranked subset of a 17-name vocabulary | [64 Python sites](../out/behavior/METHODS.md) |
| Membership in a finite grammar and a callable reference | A behavior class, its aliases and one representative | [Exact query frontiers](../out/behavior/POLICIES.md) |

The first and second interfaces need no reference answers. The third pays
for each question. Its guarantee assumes a noiseless, realizable target.
An out-of-domain program may match every answer seen so far and still differ
elsewhere. The three evaluations measure different quantities.

## Try it

For model commands, follow the [checkpoint setup](PRETRAINED_ADAPTATION.md)
and the [CPU settings](PREFIX_FIELD.md). The standard-library solver needs
neither model downloads nor inference libraries.

```sh
python harness/prefix_runtime.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --component switch \
  --prompt 'def count(items):' --count 8

python harness/prefix_runtime.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --component portfolio \
  --prompt 'def count(items):' --count 8

python harness/score_methods.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --receiver set --arity 1 \
  --prompt 'seen.'

python harness/behavior_runtime.py --task set
python harness/behavior_runtime.py --task set --answers '[[-1,0]]'
python harness/behavior_runtime.py --task set --answers '[[-1,0],[-1]]'
python harness/behavior_runtime.py --demo-unique
```

The set example first asks what happens with values `[-1,0]` and item
`-1`. Given the unchanged list, it asks about adding `-1` to an empty
set. The second answer identifies both `add(item)` and `update([item])`.
A caller can supply ordered JSON responses, including `{"error":"KeyError"}`
for an exception. Keep the profile and budget fixed throughout a session.
Use `--profile gpt2/feedback` for a model prior. The default minimizes
worst-case depth first, then mean cost. A feasible `--budget N` minimizes
the mean subject to that limit. A smaller budget truncates the minimum-depth
tree and can return `incomplete`. Use `--min-mean` to remove the depth cap.
Impossible answers return `inconsistent`. The runner validates the selected
witness before using it. The offline tests additionally recompute optimality.

For a different finite task, supply a rectangular table of canonical strings.
Rows are candidate programs and columns are legal questions. The callback
receives only a column index. No custom source code needs to be executed.

```python
from behavior_policy import Table, identify, solve

table = Table([["red", "0"], ["blue", "0"], ["red", "1"]])
weights = (3, 2, 1)
height, [(cost, plan)], states = solve(table, [weights])
status, representative, trace = identify(table, plan, weights, observe, height)
```

## Full-vocabulary prediction

The rank-four adapter, lexical correction, residual similarity and feedback
reuse a single decoder forward pass. The new `interaction` component has
18 fitted coefficients. Let a, b, c be the clipped lexical, deep and
feedback logit corrections. Regress on a, b−a and c−b crossed with a bias,
baseline token probability, scaled surprisal, recency, a one-token suffix
match and absolute disagreement between a and c. The fit minimizes a
regularized conditional log loss on the original 16 calibration files.
The normalizer includes the entire mass outside the prefix. Scores remain
defined for novel tokens. Use `--component interaction` for this component
alone. Its optional `--protected` setting preserves the LoRA greedy choice.

The `switch` component mixes eight causal distributions over the same
vocabulary. They are LoRA, lexical, deep, feedback, the previous online
mixture, two tuned caches and interaction. At each step the controller
predicts before learning the outcome. This matters even in a batched
teacher-forced evaluation. Only scores for previously observed tokens
update the posterior. Each expert sees the same prefix, regardless of the
path. Frozen inference and protected inference are external comparisons.
The switching guarantee covers the eight participating predictors.

### A bound for every expert path

Let E be the number of experts and T the number of predictions since reset.
Allocate half the prior to one uniformly chosen fixed expert. For the other
half, choose the starting expert uniformly and integrate a constant change
probability over a uniform prior on [0,1]. At a change choose uniformly
among the other E−1 experts. For any particular path with s changes its mass is

```math
w_T(s)=\frac{\mathbf{1}_{s=0}}{2E}
+\frac{1}{2ET\binom{T-1}{s}(E-1)^s}.
```

This follows by integrating the product of s change probabilities and
T−1−s stay probabilities. Every path in the same switch-count class has
the same mass. The likelihood of the mixture is a sum of nonnegative
terms, including the chosen path's likelihood times its mass. Taking
negative logarithms gives, simultaneously for every path and every stream,

```math
L_{\mathrm{switch}} \le L_{\mathrm{path}} - \log w_T(s).
```

At T=96 and E=8 the excess over the best fixed expert in hindsight is
at most 2.763 nats per window, about 0.029 nats per token. A change costs
additional bits to describe its position and destination. At high switching
rates the bound can be loose. This is a log-loss guarantee in exact
arithmetic. It implies no guarantee on top-1 accuracy, latency, or ranking
against arbitrary external predictors.

The dynamic state tracks posterior mass by expert and switch count.
After t predictions, the conditional switch probability for a path with
s previous changes is (s+1)/(t+1). Summing incoming mass from all other
experts avoids an E-by-E transition matrix. The controller uses O(Et)
state and update work at step t, in addition to computing the distributions.
The reference live implementation retains the last expert log ratios over
the vocabulary. The sparse evaluator shares an outside bin. Finite precision
can affect small masses. The path comparison is rechecked numerically.
The controller starts afresh at field positions 1 and 257, with a 352-position
field window. The underlying KV cache and inner mixture retain the warmup
at position 257. Sum the penalties separately over controller resets.

### Measurement and independent controls

[Source results](../out/switch/RESULTS.md) report both original and transfer
files. The original holdout had already been examined during development.
The second panel uses the same fixed parameters. It excludes all 48 previous
model directories and their file hashes. From Transformers 4.52.4, take
files named `X/modeling_X.py` of at least 20,000 bytes, sort by SHA-256
of `switch-v1/` plus relative path and use the first 32. The [manifest](../out/switch/transfer.json)
fixes their order and contents. Center windows on each file's token midpoint,
warm up for 256 positions and score the next 96 positions. This gives 3,072
targets per model per panel. All 11 transfer methods use the same tokens
within a checkpoint. The frozen model runs separately. The remaining
readouts share adapter statistics. Tokenization differs by checkpoint.

A separate minimum-cost dynamic program tracks the best path ending at
each expert for each exact number of switches, including 0 and 95.
Each JSON row keeps all 96 minima. Negative slack would fail evaluation.
Small-instance tests explicitly sum path probabilities and enumerate
the minima. Live cached replay checks the first 16 scored predictions
on the first original file for each checkpoint. It compares top choices,
target log probabilities and normalization. The paired bootstrap resamples
files, without correction for multiple comparisons, training variability,
shared source templates or pretraining exposure. Both panels are Python
code from one library. The measurements do not establish global superiority.

## A tight worst-case comparison with the full panel

This is an exploratory follow-up motivated by frozen SmolLM2 winning on
transfer. The eight-expert switch does not contain the frozen distribution.
The outer portfolio gives equal starting mass to all eleven predictors,
including switch itself, protected prediction and frozen inference.
It needs two forward passes and two KV caches, one frozen and one adapted.
The other ten distributions share the adapted activations. Use it when the
cost of choosing the wrong predictor matters more than a second pass.

Let p_i denote a complete causal predictor on the same observations.
For each observed token multiply each weight by that predictor's
probability of the token and renormalize. The product of conditional
forecasts telescopes to the arithmetic mean of the eleven sequence
likelihoods. For K predictors and every sequence, in exact arithmetic,

```math
L = -\log\left(K^{-1}\sum_i \exp(-L_i)\right)
\quad\Rightarrow\quad
0\le L-\min_i L_i \le \log K.
```

The worst-case additive constant is minimax optimal over unrestricted
collections of K predictors when the vocabulary has at least K symbols.
Give each predictor a distinct first symbol with probability approaching
one. Some such symbol must receive at most 1/K from any forecaster.
Choosing it makes the regret approach log K. This lower bound ranges
over possible collections. It need not be tight for a particular fixed
collection of neural models. No method can strictly beat every predictor
on every sequence under log loss.

The reported transfer portfolio starts from uniform once per checkpoint.
For each file reset all decoder caches, expose the prompt as context and
score 96 targets. Carry only the eleven log weights across files.
The global excess is at most log(11) ≈ 2.398 nats for all 3,072 targets,
or less than 0.000781 per token. Separate requests or users should have
independent state. Each posterior reset starts a new bound.
The report uses the telescoping identity on full-precision file scores.
It checks the sequential update against the closed form after every file.
This reconstructs log loss, with no inference of greedy decisions or
latency from file totals. Treat this follow-up as post-hoc.

In Python, `Portfolio.extend(prompt_ids)` starts a document. Its output
is a full vector of next-token log probabilities. Pass each observed
token to `step` to obtain the following prediction. Use `finish(last_id)`
for the last observation, then start another document. The CLI starts
fresh on each invocation. The generic `Evidence` class accepts normalized
finite log probabilities from any predictors on the same outcome space.
Do not combine incompatible tokenizations by token index.

## Real method holes with no reference oracle

The [site manifest](../out/behavior/sites.json) pins 32 SymPy 1.14.0 and
32 NetworkX 3.7 source files. The miner excludes test files, orders paths
by their hash and chooses one eligible call per file by a second hash.
A local variable needs a single syntactic assignment to a recognized
list, dict or set construction. Calls with keyword arguments or starred
arguments are excluded. Only sites with gold names in the supported
shape-compatible vocabulary qualify. This selection favors the filter.
Shallow AST inference can be wrong under shadowing or aliasing.

The model receives at most 64 tokens before the hole, clipped from at
most 512 characters. It never receives the method name or following source
at that site. All 17 alternatives encode as individual standalone tokens.
The receiver filter uses the inferred container. The shape filter additionally
uses positional arity and whether the return is consumed. These are metadata
from the surrounding call, so the filtered task assumes more information
than left-to-right completion. The structural count baseline uses 508 sites
in 79 CPython 3.12.16 standard library modules. Combined adds half the
log of one plus the matching count to the candidate log score. The
`--used` option marks a consumed return. No method text is executed.

[Per-method results](../out/behavior/METHODS.md) include exact spelling,
macro recall and paired disagreements. Append and add account for 45 of
64 sites. The best combined result of 59/64 is only one above the
model-free 58/64. SmolLM2's combined scorer gained two sites and lost
one against that prior. This is weak evidence for an incremental model
benefit. The sample is held out from the count fit, with unknown exposure
during model pretraining.

## Optimal questions under a finite behavior contract

[Six grammars](../harness/behavior_tasks.py) define 127 candidate fragments,
442 input slots across families and 120 distinguishable behaviors. Only
literal built-ins are compiled. Each cell contains the full tagged return
value or exception class. Candidates are equivalent precisely when their
entire rows agree on that family's inputs. New domains can split aliases.
A model is optional. Score each candidate through its terminating newline
with a fixed prefix token boundary. Convert relative sequence log scores
to positive integer weights by adding one to the rounded relative
likelihood times 10,000. This keeps every behavior reachable. The model
weights express a hypothetical target distribution. They do not measure
the frequency of real tasks.

For live candidates S, remaining depth h and total prior mass W(S), let
C(S,h) be zero for one behavior, infinite at zero depth with multiple
behaviors, and otherwise

```math
C(S,h)=W(S)+\min_q\sum_{a:S_{q,a}\ne\varnothing} C(S_{q,a},h-1).
```

The minimum considers separating questions only. Every correct strategy
must begin with a legal question and then solve every possible child.
Conversely, attaching the optimal children realizes that cost. Induction
proves both bounds. The first feasible h is the minimum worst-case depth.
A useful question eliminates at least one class and cannot repeat on
the same path. Enumerating larger limits up to the smaller of the number
of distinct partitions and class count minus one therefore covers the
unconstrained mean optimum too. Divide C by total weight for the mean.
This optimizes deterministic exact identification with unit-cost full
answers. A yes/no verifier, noisy tests and differing question costs
are different problems. Offline planning can take exponential work.

The compiler deduplicates partitions and uses bit masks. A second solver
reconstructs costs on unmerged source IDs and all input columns. A witness
checker validates branch coverage, leaf identity, alias preference and
cost. The checked-in [trees](../out/behavior/POLICIES.md) cover 16 priors
per grammar, with one extra witness at each strict cost improvement.
For interval predicates, the all-false target must be distinguished from
each of nine singleton intervals. Each singleton differs on just one
input, so nine probes are necessary and sufficient.

The [unique regression](../out/behavior/unique.json) adds an invalid
`append(item)` alternative to the nine set fragments. For every mode on
Pythia and GPT-2 this invalid choice had the highest sequence score.
SmolLM2 preferred `add(item)`. Rejecting the unsupported method and
asking a set-union reference two questions selected `add(item)` in all
15 cases. The audit checks all 24 set transitions, then the completed
order-preserving generator on 364 sequences of length zero through five
over three symbols. The reference supplies information missing from
unconstrained generation. This is a regression check with a known
specification.

## Reproduction

Use the [same Python and checkpoint setup](PREFIX_FIELD.md), plus SymPy
1.14.0 and NetworkX 3.7. Run from the repository root. The following uses
the committed site manifest. Running `python harness/method_sites.py`
regenerates it in place with the pinned source installations.

```sh
set -e
CACHE=$(mktemp -d)
SW=$(mktemp -d)
BH=$(mktemp -d)
keys="EleutherAI/pythia-70m HuggingFaceTB/SmolLM2-135M openai-community/gpt2"
for model in $keys
do
  python harness/collect_context.py --model-dir "$MODELS" --model "$model" --cache "$CACHE"
  python harness/score_behavior.py --model-dir "$MODELS" --model "$model" --output "$BH"
  python harness/score_methods.py --model-dir "$MODELS" --model "$model" --output "$BH"
done
python harness/measure_paths.py --cache "$CACHE" --output "$SW"
for model in $keys
do
  python harness/replay_context.py --switch --cache "$CACHE" --model-dir "$MODELS" --model "$model" --output "$SW"
  python harness/transfer_switch.py --model-dir "$MODELS" --model "$model" --output "$SW"
done
python harness/replay_portfolio.py --model-dir "$MODELS" --model EleutherAI/pythia-70m --output "$SW"
cp out/behavior/sites.json "$BH/"
python harness/compile_behavior.py --source "$BH"
PYTHONPATH=harness python -c 'import sys,pathlib,report_methods as m; print(m.render(pathlib.Path(sys.argv[1])),end="")' "$BH" > "$BH/METHODS.md"
PYTHONPATH=harness python -c 'import sys,pathlib,report_switch as m; print(m.render(pathlib.Path(sys.argv[1])),end="")' "$SW" > "$SW/RESULTS.md"
python harness/test_behavior.py
python harness/test_switch.py
```

The last two commands check the committed evidence without downloading
models. Rerunning inference requires the local checkpoints. Generated
evidence contains identifiers, hashes, statistics, scores and finite
decision trees. Model weights and third-party source files are excluded.
