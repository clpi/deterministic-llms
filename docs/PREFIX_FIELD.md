# Calibrating code predictions from activation history

[Package transfer results](../out/transport/PACKAGES.md) ·
[Longer code windows](../out/transport/CONTEXT.md) ·
[Earlier MLP experiment](TRANSPORT.md)

On the 32-file Transformers panel the mixture lowered perplexity relative
to the same rank-four adapter by 4.75% on Pythia, 3.25% on GPT-2 and
0.72% on SmolLM2. These percentages use 1 − exp(Δ NLL). The paired
file-bootstrap intervals for all three loss differences exclude zero.
Greedy accuracy changed less. Across those runs the mixture got 5,909
of 9,216 predictions right, versus 5,900 for LoRA. SmolLM2 lost two.
The CPython panel had smaller loss gains, with the SmolLM2 interval
including zero. No component consistently won both metrics.

For probability scoring with fixed greedy output, use protected mode.
For generation, the changing rankings are workload dependent. In an
informal Pythia example with a Python set, the feedback component
suggested an invalid append call. Use a separate correctness check
before executing generated code.

## Run a saved model

Use the checkpoint directories from [the pretrained setup](PRETRAINED_ADAPTATION.md).
The three included safetensors files contain learned rank-four matrices only.
The loader checks the checkpoint, tokenizer, adapter checksum and training binding.
No training files or test corpus are needed for default inference.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python harness/prefix_runtime.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --prompt 'def count(items):' --count 8
```

* The default gives a probability distribution over the whole vocabulary.
  It uses one decoder with a rank-four MLP adapter, a token-history model
  and an activation-aware model. All three share the same forward pass.
* `--surface` runs just the token-history correction. It skips the hidden
  state output and trajectory storage.
* `--protected` recalibrates while preserving the adapter's greedy token.
  The command prints greedy output, so its effect is visible in log
  probabilities from `Decoder.step` or `Decoder.extend`.
* `--feedback` selects the longer source-code profile and a fourth
  component driven by the model's own prediction errors.
  To use that component directly, pass `--feedback --component feedback`.
  The default for either profile is the online mixture.
* `--adapter PATH` opts into a trusted private cache. If absent, fit the
  rank-four matrices from the 48 pinned training files. This option bypasses
  the **published file checksum** for custom fits. Metadata, shape, dtype,
  finiteness and model binding are still checked.

Use an exclusive frozen CPU float32 decoder and one unpadded sequence.
Pass only newly observed IDs to `extend` or one ID to `step`. The result
is the log distribution for the following token. The underlying model's
context limit still applies. The correction history and posterior restart
at the next position after 96 tokens, or 352 with feedback. The ordinary KV
cache persists. Restart the decoder to forget an entire sequence.

## Why the second design keeps the direct path

On Pythia the [first candidate](TRANSPORT.md) underperformed LoRA and
even its own independent local fit. Here the original checkpoint is frozen
and [Fit](../harness/folded_activation.py) adds the rank-four update to
every MLP output projection. The second stage observes intermediate
residuals and changes the **readout**. An improvement over LoRA alone
cannot establish that extra nonlinear MLP modulation helps.

Let p be the adapter's distribution, S the set of distinct tokens already
seen in the current block and f(v) a vector of evidence features. For a
candidate v in S set s(v) = θ·f(v). For every other token use zero.
The normalizer is exactly

```text
Z = 1 - sum_{v in S} p(v) + sum_{v in S} p(v) exp(s(v))
log q(v) = log p(v) + s(v) - log Z
```

The untouched complement keeps its internal ranking. Its best logit and ID
suffice for exact top-1 comparison with S. Grouping by first occurrence
prevents duplicates from contributing twice. For fitting, minimize total
negative log likelihood plus ||θ||² with L-BFGS. This is a convex problem
because each log partition is log-sum-exp of affine functions. Finite
optimizer iterations are not an optimality certificate.

Ten surface features use occurrence count, recency, model support,
surprise at an earlier occurrence, their interactions and exact suffix
matches of lengths one through four. Nine more measure similarity in the
first, middle and final decoder residuals. The retrieval key attached
to a token at j is the representation at j−1. Only j ≤ t can affect
the prediction at t. Similarities are centered and scaled over the
available keys. Pooling uses peak similarity, attention mass and the
interaction of peak similarity with earlier surprise.

### Prediction feedback

For each already-seen token v, the forecast at position k produces the
innovation 1[x(k+1)=v] − p_k(v) once the outcome is known. The first
occurrence starts a column. No earlier forecast has to be recovered for
that token. Eleven extra features summarize cumulative innovation and
Bernoulli variance, plus raw and variance-scaled innovations under four
routes. One route matches the preceding ID exactly. The other three use
the same activation kernels as retrieval. Each route reads only completed
forecasts. An unobserved target contributes nothing. Feedback affects
the readout and leaves the model parameters fixed.

### Online mixture and guarantee

A positive prior π over components is updated by each component's probability
of the newly observed token. Predictions use the posterior from the previous
observations. The product of the mixture's probabilities telescopes to
the prior-weighted sum of component sequence probabilities. Thus for
every component i, within a block starting from its prior,

```text
total_loss(mixture) ≤ total_loss(i) − log π_i
```

This compares cumulative log loss, in real arithmetic. It does not bound
individual errors, greedy accuracy or loss relative to unrelated systems.
For a scored suffix after a warmup the relevant starting weight is the
posterior at the boundary. Across restarts the penalties add. The short
profile prior is (0.20, 0.20, 0.60) in LoRA, surface, deep order. The longer
one is (0.15, 0.15, 0.20, 0.50) with feedback appended.

### Preserving a greedy decision

For base winner w, a competing token j can overtake it along the shift ray
only when s(j) exceeds s(w). Each such j caps the strength at
(log p(w) − log p(j)) / (s(j) − s(w)). Take the minimum across tokens
and 1, reserving a 1e-7 logit margin where possible. A zero gap can force
zero strength. The unmodified complement needs only its best token. All
projected components share the same lowest-ID winner. A probability
mixture preserves the inequalities and the tie rule. The runtime raises
on any detected violation. This controls the ranking for that forward pass,
not rounding differences between full and cached model evaluation.


## Evidence and scope

* The shared MLP fit uses [48 top-level CPython modules](../out/transport/cpython.json)
  with the [original protocol](TRANSPORT.md). For Pythia, GPT-2 and SmolLM2
  the LoRA development choices were respectively .001, .004 and .004,
  all at 24 steps. The latter two runs stopped after completing LoRA and
  warp selection, before the original state-sharing comparison finished.
  The three fits were rebuilt from the pinned sources for the new panels.
* The [package panel](../out/transport/packages.json) uses 24 additional
  CPython submodules for calibration and 48 from different packages for
  scoring. Each window begins at its file's character midpoint and contains
  97 tokens. The controller and caches are reset per file. The protected
  option was added after seeing initial Pythia results and is a follow-up.
* The [longer panel](../out/transport/models.json) uses source from
  Transformers 4.52.4. From model directories with a matching
  modeling_NAME.py larger than 24,000 bytes, order by SHA-256 of filename.
  The first 16 calibrate the profile. The next 32 evaluate it. Tokenize
  the entire file. Start 256 tokens before the token midpoint, feed those
  256 positions as warmup, then score the 96 predictions from positions
  256 through 351. Warmup outcomes update the online posterior and the
  adapter sees the exact same warmup as the controller. The feedback
  profile was designed after the package study. These panels estimate
  different tasks. Do not subtract their scores to estimate context gain.
* All files in each comparison are shared across methods. Each model has
  its own tokenizer. There are no labels from another evaluation file
  in the state. Excluding test files from calibration cannot exclude
  exposure in checkpoint pretraining, especially for open source code.
* Cache baselines interpolate LoRA with a distribution over previous
  continuations. The recency grid uses exponential decay rates 0, .02,
  .1, .25 and .5. The neural grid uses final-layer cosine similarity times
  1, 5, 15, 40 or 80. For each, choose the lowest calibration loss over
  interpolation weights 0, .01, .025, .05, .1, .2 and .4. Weight 0 is
  exactly LoRA. Surface, deep and feedback are separate calibrated models.
  The frozen and uncalibrated LoRA rows do not use the 24 or 16 additional
  calibration files. They are reference points, not evidence that the
  correction beats every alternative use of the extra data.
* These measurements concern next-token likelihood and accuracy. They do
  not establish code correctness, throughput improvements or superiority
  over larger checkpoints. Loss can improve even when greedy accuracy
  falls. Short-profile replay checks the first 16 positions of one held-out
  file. Batched float32 decoder scores and cached decoding with a float64
  normalizer are numerically close, not bitwise interchangeable.

## Rebuild the evidence

Use CPython 3.12.16 with the exact Lib files in the manifests, Torch
2.7.1+cpu, Transformers 4.52.4 and NumPy 2.2.6. Run with the environment
above. Use a fresh cache for each experiment version. Intermediate files
contain derived representations and are excluded from the published data.
The context collector uses the checked-in adapter to avoid an extra fit.

```sh
CACHE=$(mktemp -d)
DEST=$(mktemp -d)
for model in EleutherAI/pythia-70m HuggingFaceTB/SmolLM2-135M openai-community/gpt2
do
  python harness/collect_prefix.py --model-dir "$MODELS" --model "$model" --cache "$CACHE"
  python harness/measure_prefix.py --model "$model" --cache "$CACHE" --output "$DEST"
  python harness/replay_prefix.py --model-dir "$MODELS" --model "$model" --cache "$CACHE" --output "$DEST"
  python harness/collect_context.py --model-dir "$MODELS" --model "$model" --cache "$CACHE"
  python harness/measure_context.py --model "$model" --cache "$CACHE" --output "$DEST"
  python harness/replay_context.py --model-dir "$MODELS" --model "$model" --cache "$CACHE" --output "$DEST"
  python harness/diagnose_context.py --model "$model" --cache "$CACHE" --output "$DEST"
done
cp out/transport/packages.json out/transport/models.json "$DEST/"
PYTHONPATH=harness python - "$DEST" <<'PY'
import sys, report_prefix, report_context
from pathlib import Path
for report in (report_prefix, report_context):
    print(report.render(Path(sys.argv[1])))
PY
python harness/test_prefix_field.py
python harness/test_prefix_reports.py
```
