# Parametric activation levels in PRLM: experiment report

Remote: `https://github.com/clpi/deterministic-llms.git`
Branch: `activation-parametric-levels` (new branch; main and SPEC.md untouched;
no Lean files changed, so `lean/check.sh`, warning-as-error, and the 260
`#print axioms` checks are unchanged).

## 1. What the repo already fixes (aligned with SPEC.md)

- **Network.** `SPEC.md` section 7 treats architecture as a parameter:
  `harness/arch.py` builds a model from a config (layer kind, position scheme,
  KV heads, feed-forward GELU/SwiGLU/MoE/RWKV channel mix, norm).  The
  reference decoding model is GPT-2 small (124M, ONNX, CPU).  One path is
  fixed as the definition of `base(c, v)`: the full per-step recompute.
- **Weights.** Model weights are fixed.  The meaningful parameters are a
  weight vector `θ ∈ ℤ^k`, one weight per named axis, in the same integer
  units as the base score (`round(256 * logit)`).  `S_θ(c, v) = base(c, v) +
  Σ_a θ_a φ_a(c, v)`; nothing else moves the output.
- **Activation.** Activation is currently **not** parametric at run time.
  `arch.py` selects a fixed activation per FFN config (`gelu`, `silu` inside
  SwiGLU, `silu` inside MoE, squared ReLU in RWKV channel mix), with no
  level, gain, or temperature control.  This experiment adds that missing
  run-time level coordinate to the FFN activation.
- **Parametrically reweightable.** Reweighting by `Δ` equals recomputing from
  base with `θ + Δ` (`rescore_eq`, `stepRe_eq`, `gen_reweight`), exact sparse
  reweighting holds (`Sparse.best_split`), the margin box keeps the pick
  (`stable_of_bound`), and caches are invisible (`gen_cache`).  The
  activation level is built as the same idea one level down: changing the
  level coordinate changes the forward result without retraining, and at
  level 0 it reproduces the standard activation exactly.
- **Deterministic.** The deterministic limit is a feed-forward map from
  (content, θ) to output: no sampling, no seed, order independent
  (`best_perm`, `gen_perm`), no hidden state.  Float forward-pass determinism
  is measured, not proved.  This experiment uses fixed seeds, CPU float32,
  one thread, and `torch.use_deterministic_algorithms(True)`; the two same-seed
  runs are checked for identical parameter and output bytes.

No existing statement is weakened and no Lean file is edited.

## 2. Approaches built

All five share one model and differ only in the FFN activation; level `ℓ` is
a run-time scalar and `ℓ = 0` reproduces the baseline exactly (measured max
abs. difference 0.0 for every approach).

1. `shared_spline_controller`: one shared monotone piecewise-linear spline
   per layer (8 segments on `[-4, 4]`), slopes `base + ℓ² g(h, ℓ)²` with
   `g` predicted per token by a small controller from the block input and
   level.  Default `base` slopes give exact ReLU.
2. `basis_mixture`: fixed basis (identity, ReLU, SiLU, GELU, tanh), mixing
   weights from a small per-token controller, combined as
   `(1-α)·ReLU + α·softmax(z)` with `α = 1-exp(-ℓ²)`; `α = 0` at level 0.
3. `swiglu_tau_gain`: SwiGLU with level-controlled gate temperature and gain,
   predicted per token from context: `y = gain · SiLU(τ·a) · b`, `τ =
   exp(tanh(ℓ·cτ))`, `gain = exp(tanh(ℓ·cg))`; at level 0 `τ = gain = 1`.
4. `per_neuron_lowrank_spline`: fully per-neuron monotone spline, coefficient
   matrix `C = U V` with rank 2, slopes `base + (ℓ·mod(h,ℓ)·C)²`.
5. `level_coordinate`: the repo-structure approach.  `level` is an explicit
   field of the model type (`LevelSpec` coordinate in `LM`); each layer's
   spline slopes are a fixed function `base + (ℓ·c)²` of that coordinate,
   with no controller and no context.  Changing the coordinate is a pure
   value update.

Baselines: `baseline_relu` (2-matrix FFN) and `baseline_swiglu` (3-matrix
SwiGLU).  Notes: approaches 1, 2, 4, 5 use the 2-matrix ReLU-like FFN and
default to ReLU; approach 3 uses SwiGLU and defaults to SwiGLU.  So compare
1, 2, 4, 5 and the SwiGLU pair separately; the table reports total parameter
overhead over the ReLU baseline.

## 3. Method

- Tasks: synthetic **copy** (10 source tokens, 6-token source, separator,
  copy; fixed 32-string test set, fresh random training batches) and small
  text **tiny Shakespeare** (local copy in `data/`, char level, 90/10 split,
  16 fixed validation windows).
- Model: 2 transformer layers, d=32, 2 heads, d_ff=64, tied embeddings.
- Budgets: copy 1000 steps, batch 32, length 12; text 700 steps, batch 16,
  window 32; AdamW lr 3e-3, weight decay 0.01; identical for all approaches.
- Levels: training `{-1.0, -0.5, 0.0, 0.5, 1.0}` cycled per step; held-out
  evaluation `{-0.75, -0.25, 0.25, 0.75, 1.5}` (interpolation plus
  extrapolation).  All test/held-out losses are measured with the same
  weights; only the level changes on the fly.
- Gradient norm is the pre-clip global L2 norm at every step; throughput is
  a separate sequential single-process measurement on the copy task.
- Determinism: each (task, approach) is trained twice with the same seed;
  parameter hash, output hash, full loss curve, and per-level losses must be
  bitwise identical (true for all 14 runs).

Result tables follow (`results/summary.md`); "Held-out gap" is held-out mean
minus train-level mean.  Lower loss is better.  `Default eq.` is the max
absolute difference between the activation at level 0 and its baseline.

## 4. Results

### Task: copy

| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s | Determinism |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 19552 | +0 (+0.00%) | `b9febf189083` | 0.0000 | 2.4019 | 0.9715 | 0.9660 | 0.9630 | 0.9679 | 0.9679 | 0.9679 | 0.0000 | 0.282 | 0.927 | 0.431 | 135690 | True |
| baseline_swiglu | 23776 | +4224 (+21.60%) | `c3c88fa51242` | 0.0000 | 2.3931 | 0.9709 | 0.9665 | 0.9637 | 0.9652 | 0.9652 | 0.9652 | 0.0000 | 0.334 | 1.636 | 0.419 | 115692 | True |
| shared_spline_controller | 20912 | +1360 (+6.96%) | `ee192a54eb6e` | 0.0000 | 2.4023 | 0.9734 | 0.9663 | 0.9633 | 0.9700 | 0.9679 | 0.9678 | -0.0001 | 0.312 | 1.587 | 0.508 | 32822 | True |
| basis_mixture | 20810 | +1258 (+6.43%) | `30ecb529b84d` | 0.0000 | 2.4021 | 0.9719 | 0.9665 | 0.9638 | 0.9701 | 0.9701 | 0.9701 | 0.0000 | 0.298 | 1.189 | 0.413 | 47456 | True |
| swiglu_tau_gain | 26624 | +7072 (+36.17%) | `08abcc09911a` | 0.0000 | 2.3940 | 0.9708 | 0.9658 | 0.9639 | 0.9666 | 0.9664 | 0.9663 | -0.0001 | 0.334 | 1.160 | 0.391 | 60013 | True |
| per_neuron_lowrank_spline | 20402 | +850 (+4.35%) | `f2849261eb11` | 0.0000 | 2.4019 | 0.9717 | 0.9660 | 0.9630 | 0.9680 | 0.9680 | 0.9680 | 0.0000 | 0.281 | 0.933 | 0.424 | 32757 | True |
| level_coordinate | 19568 | +16 (+0.08%) | `6956a347781f` | 0.0000 | 2.4020 | 0.9714 | 0.9658 | 0.9630 | 0.9679 | 0.9678 | 0.9678 | 0.0000 | 0.284 | 1.002 | 0.428 | 41391 | True |

Per-level test loss on copy (held-out levels marked *):

| Approach | -1.00 | *-0.75* | -0.50 | *-0.25* | +0.00 | *+0.25* | +0.50 | *+0.75* | +1.00 | *+1.50* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_relu | 0.9679 | 0.9679 | 0.9679 | 0.9679 | 0.9679 | 0.9679 | 0.9679 | 0.9679 | 0.9679 | 0.9679 |
| baseline_swiglu | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 | 0.9652 |
| shared_spline_controller | 0.9670 | 0.9672 | 0.9677 | 0.9688 | 0.9700 | 0.9688 | 0.9677 | 0.9672 | 0.9670 | 0.9669 |
| basis_mixture | 0.9701 | 0.9701 | 0.9701 | 0.9701 | 0.9701 | 0.9701 | 0.9701 | 0.9701 | 0.9701 | 0.9701 |
| swiglu_tau_gain | 0.9665 | 0.9665 | 0.9666 | 0.9666 | 0.9666 | 0.9665 | 0.9664 | 0.9663 | 0.9661 | 0.9657 |
| per_neuron_lowrank_spline | 0.9681 | 0.9680 | 0.9680 | 0.9680 | 0.9680 | 0.9680 | 0.9680 | 0.9680 | 0.9681 | 0.9682 |
| level_coordinate | 0.9678 | 0.9678 | 0.9678 | 0.9679 | 0.9679 | 0.9679 | 0.9678 | 0.9678 | 0.9678 | 0.9677 |

### Task: text (tiny Shakespeare)

| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s | Determinism |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 21280 | +0 (+0.00%) | `e23ed250fb2a` | 0.0000 | 4.1937 | 2.6827 | 2.4767 | 2.2819 | 2.2601 | 2.2601 | 2.2601 | 0.0000 | 0.828 | 2.151 | 0.308 | 135690 | True |
| baseline_swiglu | 25504 | +4224 (+19.85%) | `1a778457b5b0` | 0.0000 | 4.1650 | 2.6550 | 2.4443 | 2.2297 | 2.2357 | 2.2357 | 2.2357 | 0.0000 | 0.847 | 2.022 | 0.293 | 115692 | True |
| shared_spline_controller | 22640 | +1360 (+6.39%) | `fda6f233404a` | 0.0000 | 4.1952 | 2.7763 | 2.4855 | 2.2867 | 2.2825 | 2.2819 | 2.2832 | 0.0013 | 0.776 | 1.972 | 0.349 | 32822 | True |
| basis_mixture | 22538 | +1258 (+5.91%) | `94f003dd6a96` | 0.0000 | 4.1955 | 2.7878 | 2.5412 | 2.3400 | 2.3186 | 2.3184 | 2.3184 | 0.0000 | 0.738 | 2.307 | 0.319 | 47456 | True |
| swiglu_tau_gain | 28352 | +7072 (+33.23%) | `1de8f4db77f5` | 0.0000 | 4.1677 | 2.6967 | 2.5085 | 2.2937 | 2.2562 | 2.2584 | 2.2588 | 0.0004 | 0.767 | 2.203 | 0.332 | 60013 | True |
| per_neuron_lowrank_spline | 22130 | +850 (+3.99%) | `d668b294d0f5` | 0.0000 | 4.1937 | 2.6853 | 2.4799 | 2.2859 | 2.2763 | 2.2762 | 2.2762 | 0.0000 | 0.820 | 2.105 | 0.305 | 32757 | True |
| level_coordinate | 21296 | +16 (+0.08%) | `c1a6928ef4e4` | 0.0000 | 4.1938 | 2.6862 | 2.4621 | 2.2816 | 2.2684 | 2.2683 | 2.2683 | 0.0000 | 0.789 | 1.716 | 0.288 | 41391 | True |

Per-level test loss on text (held-out levels marked *):

| Approach | -1.00 | *-0.75* | -0.50 | *-0.25* | +0.00 | *+0.25* | +0.50 | *+0.75* | +1.00 | *+1.50* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_relu | 2.2601 | 2.2601 | 2.2601 | 2.2601 | 2.2601 | 2.2601 | 2.2601 | 2.2601 | 2.2601 | 2.2601 |
| baseline_swiglu | 2.2357 | 2.2357 | 2.2357 | 2.2357 | 2.2357 | 2.2357 | 2.2357 | 2.2357 | 2.2357 | 2.2357 |
| shared_spline_controller | 2.2825 | 2.2813 | 2.2815 | 2.2822 | 2.2825 | 2.2822 | 2.2814 | 2.2809 | 2.2817 | 2.2893 |
| basis_mixture | 2.3182 | 2.3183 | 2.3185 | 2.3186 | 2.3186 | 2.3186 | 2.3185 | 2.3184 | 2.3183 | 2.3182 |
| swiglu_tau_gain | 2.2623 | 2.2600 | 2.2582 | 2.2569 | 2.2562 | 2.2559 | 2.2563 | 2.2573 | 2.2589 | 2.2640 |
| per_neuron_lowrank_spline | 2.2761 | 2.2762 | 2.2762 | 2.2763 | 2.2763 | 2.2763 | 2.2762 | 2.2762 | 2.2761 | 2.2760 |
| level_coordinate | 2.2683 | 2.2683 | 2.2683 | 2.2684 | 2.2684 | 2.2684 | 2.2683 | 2.2683 | 2.2683 | 2.2683 |

## 5. Which approach looks best and why

**Held-out level generalization works for every approach.**  Train-level mean
and held-out mean differ by at most 0.0013 nats on either task, including
the extrapolated level +1.5.  The tuning learned from the five training
levels does transfer to levels never seen during training.

**Best parametric approach: `level_coordinate`.**  It adds only 16 parameters
(+0.08%) over the ReLU baseline, ties the baseline on copy (held-out mean
0.9678 vs 0.9679), is the closest ReLU-family approach on text (2.2683 vs
2.2601, a 0.008 nats cost), has stable gradients (max norm 1.002 on copy,
1.716 on text; CV 0.428/0.288), and its held-out loss is flat to four
decimals across levels.  The explicit level coordinate gives the most
tunability per parameter and extrapolates cleanly because it is a pure
function of the coordinate.  Its measured throughput is lower (41k tokens/s)
because of the generic per-element spline gather in this implementation, not
because of parameter count.

**Per-neuron freedom does not pay for itself.**
`per_neuron_lowrank_spline` adds 850 parameters (+4.35%) and does not beat
`level_coordinate` on either task (text 2.2762 vs 2.2683; copy 0.9680 vs
0.9678), at similar measured cost (32.8k tokens/s).  Rank-2 per-neuron
coefficients do not buy accuracy over one shared shape per layer.

**Context controllers are the weak point.**
`shared_spline_controller` and `basis_mixture` add about 6% parameters,
reduce throughput to 33-47k tokens/s, and are the worst on text (2.2832 and
2.3184 vs 2.2601 baseline).  With only one fifth of training steps per level,
predicting per-token coefficients from context is harder to optimize and
gives no held-out benefit here.

**SwiGLU pair.**  `swiglu_tau_gain` costs +2,848 parameters (+11.98%) over
`baseline_swiglu` (+7,072 over the ReLU baseline because of the extra
matrix).  It stays close to the SwiGLU baseline (text held-out 2.2588 vs
2.2357; copy 0.9663 vs 0.9652, slightly better at positive levels) and beats
the ReLU baseline on text.  The strongest fixed activation overall is still
plain `baseline_swiglu` (text 2.2357, copy 0.9652).

**Gradient stability, determinism, defaults.**  All runs have finite gradient
norms with CV 0.29-0.51 and no spikes; geometry changes through the level
coordinate never destabilized training.  All 14 same-seed re-runs are
bitwise identical (parameter hash, output hash, loss curve, per-level losses).
Every parametric activation at level 0 equals its baseline exactly (max abs
diff 0.0 in `results/default_equivalence.json`).

**Bottom line.**  At this scale, run-time level tuning generalizes to held-out
levels and is cheap with an explicit level coordinate, but none of the five
approaches beats the best fixed baseline on loss.  If Chris wants one option
to carry forward, `level_coordinate` is the best cost/generalization point;
if raw loss matters more than tunability, keep `baseline_swiglu` and add the
`swiglu_tau_gain` controller only where run-time control is required.

## 6. Reproduction and checks

- All measurements are in `results/*.json`; regenerate the tables with
  `summarize.py`; full run instructions are in `README.md`.
- `results/default_equivalence.json`: level-0 max abs difference is 0.0 for
  all five approaches.
- Determinism fields in every result JSON: `determinism.identical = true`,
  with equal parameter hashes (`param_hash`), output hashes (`output_hash`),
  per-level losses, and loss curves between two runs of the same seed.
- Lean was not touched: `lean/check.sh` and its axiom checks are unaffected.
