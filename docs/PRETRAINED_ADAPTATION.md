# Unified parametric adaptation of frozen pretrained models

This is the next implementation cut of the shared coordinate atlas, not a
separate learned model. The same integer `Axis`, `Frame`, `Atlas`, hierarchical
`State`, exact candidate admission and `optimize` implementation serve the
NumPy architecture harness and frozen Torch checkpoints. Upstream PR #33's
`return_hidden` full/step interface is preserved in the merged implementation.
Its exact inverse control-path theorem domain remains distinct from nonlinear
pretrained computations; no inverse path certificate is silently extended.

## Semantic boundary

A backend supplies actual activation descriptors to `Plan.bind_sites`. GPT-2
(GPT2), Pythia (GPTNeoX), and SmolLM2 (Llama) bind existing activation,
normalization, mixer, FFN, query scale, and output controls at actual modules.
Supported sparse/low-rank directions act as fused linear output deltas without
copying or updating pretrained arrays. Integral unit-sign factor bases are
required for that fused semantics. Dormant rules leave the original path
unmodified. Unsupported operations (including general attention age/decay,
expert routing, precision, and non-integral factor bases on these backends)
fail closed. The NumPy reference still implements its previously admitted
operator domains. No backend equivalence is inferred across different model
architectures or floating-point reduction orders.

The differentiable forward uses actual integer state coefficients and a
straight-through tangent for derivatives of quantized coordinates; inactive
coefficients receive tangent support without mutating pretrained weights.
Gradient, analytic, feedback and direct search are all proposals to the
existing exact integer admission loop. The guard must be observed context,
not a withheld answer. This is real backpropagation through the frozen model
with respect to the small coordinate vector, not backpropagation-free TTT.
The gradient is a local relaxation, not a discrete optimality theorem.

### Structural specialization

A fixed observed context is a versioned computation cut. The actual layer
invocation inputs and masks from one ordinary cold forward are retained.
For any admitted candidate, only the suffix from its earliest changed
operator is executed. A final readout-only control does not execute a decoder
layer. A lexical-memory-only candidate needs no neural layer or readout.
Unknown parameter paths and global effects conservatively fall back to cold
execution. No KV approximation, learned reuse heuristic, or cache from an
untrusted snapshot is used. Differentiation still performs a cold forward
because its tangent can reach earlier layers.

### Variable projection across the neural and distribution state

Add a lexical-memory coordinate to the same atlas. For each already-visible
prefix, the output distribution is

    P(w) = (1 - w) P_neural + w P_empirical_prefix.

Conditional on a neural state, guard loss is a sum of negative logs of
affine positive functions. Its second derivative in the open domain is a
sum of nonnegative squared terms divided by squared probabilities. Therefore
the scalar conditional continuous objective is convex; the finite integer
lattice can also be exhaustively profiled without rerunning the neural model
at each tick. Profile all 161 ticks of w = 0..160 / 256 using captured target
probabilities, propose the best candidate and independently admit its actual
model realization. Robust mode additionally compares both guard halves to
the observed baseline before comparing average loss. This is conditional
finite profiling, not a proof of neural global optimization, stability,
cross-hardware replay, or future improvement.

## Pretrained qualification

The pinned public test dataset is WikiText-2 raw test. Each model uses 8 rows
in an initial campaign and 8 different rows in an exploratory follow-up;
each window uses the first 96 tokens, gradient-fit labels only among positions
1..39, guard labels 40..63, and teacher-forced held-out labels 64..95.
The follow-up removes all eight initial rows before deterministic
midpoint sampling. No held-out future token is passed to the adaptation
problem. The cache baseline uses causal prequential updates. Model and tokenizer
asset SHA-256s and exact revisions are recorded. The base was frozen for the
entire experiment. Two-step last-projection rank-4 LoRA and four-virtual-token
soft-prompt Adam baselines are actual local implementations of those adaptation
mechanisms, not full reproductions of every paper's training protocol.

The original failing experiment is in `INITIAL.json`, including its contract,
per-token losses, selected coordinates, proposal attempts and receipt digests.
Its initial cold producer predated the later suffix and memory specialization;
current reproduction is of the follow-up. Both files remain independently
arithmetic-auditable. The final `RESULTS.json` has 24 model/window pairs,
768 held-out target tokens per method across models (256 each); model
tokenizers differ, so within-model comparisons are primary. The follow-up
is exploratory because the methods were revised after the first experiment,
not a claim of an independently designed external generalization result.

| Model | Frozen | Profiled joint | Unigram cache | Best observed method |
|---|---:|---:|---:|---|
| Pythia-70m | 4.66663 | 4.64100 | 4.64171 | Profiled joint (4.64100) |
| SmolLM2-135M | 3.64598 | 3.63944 | 3.63559 | Unigram cache (3.63559) |
| GPT-2 | 4.04108 | 4.04088 | 4.04108 | Joint hybrid (4.03522) |

Values are mean held-out negative log likelihood (nats/token; lower is
better). The profiled method improves over frozen on all three in this
small sample, but loses to other methods on two of three. Its small Pythia
win over the cache is not statistical proof. Both robust and unrestricted
admissions are observed-context guarantees only. No claim of universal
competitiveness, large-model quality or cost dominance follows. Methods have
different forward/backward, profile, and layer/readout charges; the saved
per-method records expose them rather than calling candidate counts
equal compute. Do not choose a deployment method from these test rows and
then call the same rows fresh tests.

### Actual weight execution repair measurement

The diagnostic run uses seven predetermined settings, three paired alternating
cold vs retained-cut timings, includes initial cut construction, and checks
every logit bitwise against independent cold execution. `REPAIR.json` was
measured with the quality experiment concurrently active; `REPAIR_ISOLATED.json`
repeats after that experiment with no other experiment active. These are
single-CPU, short-context, late-layer localized tests, not a general
end-to-end adaptation speed comparison.

## Reproduction

With Python 3.12, torch 2.7.1+cpu, transformers 4.52.4, huggingface-hub
0.32.4, safetensors 0.5.3, pyarrow 19.0.1, NumPy 2.6.0 (see recorded version):

```sh
python harness/fetch_pretrained_adaptation.py --model-dir /tmp/prlm-models --dataset /tmp/wikitext2-test.parquet
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python harness/measure_pretrained_adaptation.py --model-dir /tmp/prlm-models --dataset /tmp/wikitext2-test.parquet --output /tmp/pretrained-result.json
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python harness/measure_pretrained_repair.py --model-dir /tmp/prlm-models --output /tmp/pretrained-repair.json
python harness/verify_pretrained_adaptation.py
python harness/test_pretrained_adaptation.py -v
```

Tests also pass against the repository's current CI torch 2.15.0+cpu and
transformers 5.24.1 (tiny native architecture implementations). Actual weight
campaign was performed on the pinned 4.52.4 adapter; cross-version numerical
equivalence is not claimed.

## Remaining closure

- Train the atlas/directions and controller on a separate development corpus;
  freeze them before larger held-out qualification and measure a stronger
  published-method floor with equal total compute.
- Implement additional backend lenses for true recurrent/attention retention,
  routing, precision, tied/quantized weights, and use certified block sharing
  across token and session cuts rather than only fixed-context suffix replay.
- Prove numeric error certificates over actual neural operators and entire
  admitted state regions; certify guard bounds with statistical assumptions
  before using them as evidence about future quality.
- Extend to large pretrained checkpoints, longer tasks, real proof/compiler
  verifiers, accelerators, and fully accounted full-model dynamic evaluation.
- Integrate meta-optimizer scheduling under actual deterministic work budgets.
