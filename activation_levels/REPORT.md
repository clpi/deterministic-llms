# Parametric activation levels in PRLM: experiment report

Remote: `https://github.com/clpi/deterministic-llms.git`
Branch: `activation-parametric-levels` (new branch; main and SPEC.md untouched;
no Lean files changed, so `lean/check.sh`, warning-as-error, and the 260
`#print axioms` checks are unchanged).

This is the long-budget rerun.  Copy runs 3000 steps (was 1000) and text runs
3000 steps (was 700).  The copy loss is now measured on the SEP and copy
targets only (positions 5..11): the first five targets are random source
tokens, so the old metric had a 0.96 floor that hid convergence.  With this
metric the copy task converges to 0.0001 nats for every approach.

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
default to ReLU; approach 3 uses SwiGLU and defaults to SwiGLU.  Compare 1,
2, 4, 5 with `baseline_relu`, and approach 3 with `baseline_swiglu`.  The
table reports total parameter overhead over the ReLU baseline.

## 3. Method

- Tasks: synthetic **copy** (10 source tokens, 6-token source, separator,
  copy; fixed 32-string test set, fresh random training batches; loss on SEP
  and copy targets) and small text **tiny Shakespeare** (local copy in
  `data/`, char level, 90/10 split, 16 fixed validation windows).
- Model: 2 transformer layers, d=32, 2 heads, d_ff=64, tied embeddings.
- Budgets: copy 3000 steps, batch 32, length 12; text 3000 steps, batch 16,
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

## 4. Results (long budget)

### Task: copy (3000 steps, converged)

| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s | Determinism |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 19552 | +0 (+0.00%) | `f341a9885a6c` | 0.0000 | 2.4099 | 0.0008 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.024 | 2.134 | 6.231 | 120162 | True |
| baseline_swiglu | 23776 | +4224 (+21.60%) | `af0ba542f921` | 0.0000 | 2.3997 | 0.0008 | 0.0004 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.045 | 6.523 | 6.541 | 88128 | True |
| shared_spline_controller | 20912 | +1360 (+6.96%) | `353f47aae3b4` | 0.0000 | 2.4061 | 0.0009 | 0.0003 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.025 | 2.397 | 6.204 | 46105 | True |
| basis_mixture | 20810 | +1258 (+6.43%) | `ae2acdf73413` | 0.0000 | 2.4109 | 0.0008 | 0.0003 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.028 | 2.426 | 6.424 | 52554 | True |
| swiglu_tau_gain | 26624 | +7072 (+36.17%) | `94ca4c04f964` | 0.0000 | 2.3984 | 0.0008 | 0.0003 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.052 | 5.963 | 6.608 | 58164 | True |
| per_neuron_lowrank_spline | 20402 | +850 (+4.35%) | `ea5be4804b0e` | 0.0000 | 2.4099 | 0.0008 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.024 | 2.083 | 6.220 | 37792 | True |
| level_coordinate | 19568 | +16 (+0.08%) | `4e5bc6bcc105` | 0.0000 | 2.4100 | 0.0008 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.024 | 2.080 | 6.274 | 50629 | True |

Per-level test loss on copy: every approach is 0.0001 at every level,
including held-out levels (to 4 decimals).  Copy is fully converged; all
approaches tie at final loss.  At the halfway point the ordering is
`baseline_relu`, `per_neuron_lowrank_spline`, `level_coordinate` (0.0002),
then `shared_spline_controller`, `basis_mixture`, `swiglu_tau_gain` (0.0003),
then `baseline_swiglu` (0.0004).

### Task: text (3000 steps, tiny Shakespeare)

| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s | Determinism |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 21280 | +0 (+0.00%) | `cc068e9c3652` | 0.0000 | 4.1937 | 2.2716 | 2.0726 | 1.9596 | 2.0245 | 2.0245 | 2.0245 | 0.0000 | 1.137 | 2.275 | 0.220 | 120162 | True |
| baseline_swiglu | 25504 | +4224 (+19.85%) | `39e01b1df7f5` | 0.0000 | 4.1650 | 2.2000 | 2.0001 | 1.8817 | 1.9692 | 1.9692 | 1.9692 | 0.0000 | 1.004 | 2.062 | 0.170 | 88128 | True |
| shared_spline_controller | 22640 | +1360 (+6.39%) | `4da32ba61153` | 0.0000 | 4.1952 | 2.2757 | 2.0863 | 1.9643 | 2.0602 | 2.0609 | 2.0626 | 0.0017 | 1.094 | 2.902 | 0.243 | 46105 | True |
| basis_mixture | 22538 | +1258 (+5.91%) | `c782c95d70b0` | 0.0000 | 4.1955 | 2.3192 | 2.1411 | 1.9851 | 2.0803 | 2.0797 | 2.0798 | 0.0001 | 1.043 | 2.307 | 0.242 | 52554 | True |
| swiglu_tau_gain | 28352 | +7072 (+33.23%) | `6638b157c1c2` | 0.0000 | 4.1677 | 2.2757 | 2.0497 | 1.9111 | 1.9940 | 1.9954 | 1.9967 | 0.0013 | 0.979 | 2.203 | 0.199 | 58164 | True |
| per_neuron_lowrank_spline | 22130 | +850 (+3.99%) | `c792f4167431` | 0.0000 | 4.1937 | 2.2730 | 2.0672 | 1.9496 | 2.0562 | 2.0578 | 2.0587 | 0.0009 | 1.123 | 2.105 | 0.220 | 37792 | True |
| level_coordinate | 21296 | +16 (+0.08%) | `c42ae55c8bba` | 0.0000 | 4.1938 | 2.2645 | 2.0637 | 1.9567 | 2.0480 | 2.0486 | 2.0490 | 0.0005 | 1.115 | 2.287 | 0.226 | 50629 | True |

Per-level test loss on text (held-out levels marked *):

| Approach | -1.00 | *-0.75* | -0.50 | *-0.25* | +0.00 | *+0.25* | +0.50 | *+0.75* | +1.00 | *+1.50* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_relu | 2.0245 | 2.0245 | 2.0245 | 2.0245 | 2.0245 | 2.0245 | 2.0245 | 2.0245 | 2.0245 | 2.0245 |
| baseline_swiglu | 1.9692 | 1.9692 | 1.9692 | 1.9692 | 1.9692 | 1.9692 | 1.9692 | 1.9692 | 1.9692 | 1.9692 |
| shared_spline_controller | 2.0622 | 2.0604 | 2.0599 | 2.0600 | 2.0602 | 2.0600 | 2.0599 | 2.0604 | 2.0622 | 2.0723 |
| basis_mixture | 2.0799 | 2.0794 | 2.0795 | 2.0800 | 2.0803 | 2.0800 | 2.0794 | 2.0792 | 2.0794 | 2.0805 |
| swiglu_tau_gain | 1.9945 | 1.9939 | 1.9935 | 1.9936 | 1.9940 | 1.9948 | 1.9959 | 1.9974 | 1.9992 | 2.0037 |
| per_neuron_lowrank_spline | 2.0595 | 2.0578 | 2.0568 | 2.0563 | 2.0562 | 2.0563 | 2.0568 | 2.0578 | 2.0595 | 2.0653 |
| level_coordinate | 2.0492 | 2.0486 | 2.0482 | 2.0481 | 2.0480 | 2.0481 | 2.0482 | 2.0486 | 2.0492 | 2.0517 |

## 5. Does any parametric approach beat its baseline?

**No.**  With the longer budget:

- **Copy (converged to 0.0001):** all five parametric approaches tie
  `baseline_relu` / `baseline_swiglu` at final loss.  No approach beats its
  baseline; all are indistinguishable at 4 decimals.  At 25% and 50% of
  training the ReLU-family approaches are at or slightly ahead of baseline
  in a noisy, sub-0.0001 way, and by the end the task is solved.
- **Text (3000 steps):** the gaps are larger and stable.  `level_coordinate`
  (2.0490) and `per_neuron_lowrank_spline` (2.0587) are the closest to
  `baseline_relu` (2.0245) but each is worse by 0.0245 and 0.0342 nats.
  `shared_spline_controller` (2.0626) and `basis_mixture` (2.0798) are worse
  still.  `swiglu_tau_gain` (1.9967) beats `baseline_relu` because SwiGLU is
  its base architecture, but it loses to its own baseline `baseline_swiglu`
  (1.9692) by 0.0275 nats.
- **Held-out levels still generalize.**  For every approach the held-out
  mean is within 0.0017 nats of the train-level mean on both tasks.  The
  small degradation appears at the extrapolated level +1.5 (for example
  `swiglu_tau_gain` goes from 1.9940 at level 0 to 2.0037 at +1.5; `level_coordinate`
  from 2.0480 to 2.0517).  No approach overfits the training levels.
- **Parameter cost vs benefit.**  `level_coordinate` remains the best
  parametric point: +16 params (+0.08%), converged copy, closest ReLU-family
  text loss, deterministic, stable gradients.  Per-neuron freedom costs
  +850 params (+4.35%) and does not help.  Context controllers cost about
  +6% params and 46-53k tokens/s and are the worst on text.  `swiglu_tau_gain`
  adds +2,848 params over `baseline_swiglu` (+11.98%) and does not recover
  the SwiGLU baseline loss.
- **Gradient stability.**  On text, gradient norms are stable for all
  approaches (CV 0.17-0.24, max 2.06-2.90, no non-finite values).  On
  converged copy, CV rises to about 6 because the mean norm collapses toward
  zero as the loss reaches 0; maximum norms stay finite (2.08-6.52).
- **Determinism and defaults.**  All 14 same-seed re-runs are bitwise
  identical; every activation at level 0 equals its baseline exactly (max
  abs diff 0.0).

**Bottom line.**  Longer training and a converged copy task do not make any
parametric activation beat its baseline.  The explicit level coordinate is
the cheapest way to get run-time level control, and its held-out behavior
generalizes, but on these tasks it is still slightly worse than the fixed
baseline.  Plain `baseline_swiglu` remains the best raw loss.

## 6. Reproduction and checks

- All measurements are in `results/*.json`; regenerate the tables with
  `summarize.py`; full run instructions are in `README.md`.
- `results/default_equivalence.json`: level-0 max abs difference is 0.0 for
  all five approaches.
- Determinism fields in every result JSON: `determinism.identical = true`,
  with equal parameter hashes, output hashes, per-level losses, and loss
  curves between two runs of the same seed.
- Lean was not touched: `lean/check.sh` and its axiom checks are unaffected.
