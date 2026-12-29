# Parametric activation levels in PRLM: experiment report

Remote: `https://github.com/clpi/deterministic-llms.git`
Branch: `activation-parametric-levels` (new branch; main and SPEC.md untouched;
no Lean files changed, so `lean/check.sh`, warning-as-error, and the 260
`#print axioms` checks are unchanged).

This is the **wider, per-level balanced schedule** rerun, with a 5-seed check
of the three key text configs (section 5b).  Copy and text each
run 3600 steps (400 on each of 9 training levels) on the level grid
`[-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]`.  Held-out levels are the
points between training levels and the outer extrapolation at `-2.5` and
`+2.5`: `[-2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.5]`.
The previous run used 3000 steps on 5 training levels `[-1.0 .. 1.0]` and
held-out levels up to `+1.5`.  Copy loss counts only SEP and copy targets
(positions 5..11); the first five targets are random source tokens.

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
- Budgets: copy 3600 steps, batch 32, length 12; text 3600 steps, batch 16,
  window 32; AdamW lr 3e-3, weight decay 0.01; identical for all approaches.
- Levels: 9 training levels, cycled per step, 400 steps per level.  Held-out
  evaluation on 10 unseen levels (interpolation plus extrapolation at ±2.5).
  All test/held-out losses use the same weights; only the level changes on
  the fly.
- Gradient norm is the pre-clip global L2 norm at every step; throughput is
  a separate sequential single-process measurement on the copy task.
- Determinism: each (task, approach) is trained twice with the same seed;
  parameter hash, output hash, full loss curve, and per-level losses must be
  bitwise identical (true for all 14 runs).

Result tables follow (`results/summary.md`); "Held-out gap" is held-out mean
minus train-level mean.  Lower loss is better.  `Default eq.` is the max
absolute difference between the activation at level 0 and its baseline.

## 4. Results (wider, per-level balanced schedule)

### Task: copy (3600 steps, 400 per level, converged)

| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s | Determinism |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 19552 | +0 (+0.00%) | `7e901e28772e` | 0.0000 | 2.4099 | 0.0006 | 0.0002 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.020 | 2.134 | 6.829 | 132177 | True |
| baseline_swiglu | 23776 | +4224 (+21.60%) | `3a5c7d2688b8` | 0.0000 | 2.3997 | 0.0006 | 0.0003 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.037 | 6.523 | 7.171 | 116878 | True |
| shared_spline_controller | 20912 | +1360 (+6.96%) | `57e5af74037e` | 0.0000 | 2.3997 | 0.0006 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.040 | 4.947 | 6.343 | 54274 | True |
| basis_mixture | 20810 | +1258 (+6.43%) | `4b564f57635c` | 0.0000 | 2.4113 | 0.0007 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.022 | 2.073 | 6.777 | 61149 | True |
| swiglu_tau_gain | 26624 | +7072 (+36.17%) | `25efb336fa33` | 0.0000 | 2.4013 | 0.0006 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.050 | 11.452 | 7.598 | 79340 | True |
| per_neuron_lowrank_spline | 20402 | +850 (+4.35%) | `cc51b28a734d` | 0.0000 | 2.4099 | 0.0006 | 0.0002 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0000 | 0.038 | 10.214 | 7.525 | 37992 | True |
| level_coordinate | 19568 | +16 (+0.08%) | `39fb5d810dde` | 0.0000 | 2.4101 | 0.0006 | 0.0002 | 0.0000 | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.022 | 3.811 | 7.240 | 52122 | True |

Copy is still converged: every approach is 0.0000–0.0002 nats at every
level.  `baseline_relu` has 0.0000 at all levels; `level_coordinate` is
0.0000 at most levels and 0.0001 at a few; the others are 0.0001–0.0002.
No approach beats its baseline in a meaningful way.

### Task: text (3600 steps, 400 per level, tiny Shakespeare)

| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s | Determinism |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 21280 | +0 (+0.00%) | `3eae01ec45ae` | 0.0000 | 4.1937 | 2.1788 | 2.0322 | 1.9308 | 1.9958 | 1.9958 | 1.9958 | 0.0000 | 1.159 | 2.275 | 0.207 | 132177 | True |
| baseline_swiglu | 25504 | +4224 (+19.85%) | `9e94a88be060` | 0.0000 | 4.1650 | 2.1206 | 1.9401 | 1.8537 | 1.9253 | 1.9253 | 1.9253 | 0.0000 | 1.006 | 2.062 | 0.158 | 116878 | True |
| shared_spline_controller | 22640 | +1360 (+6.39%) | `84e7ae359b1a` | 0.0000 | 4.1913 | 2.3241 | 2.1476 | 1.9879 | 2.0577 | 2.0569 | 2.0587 | 0.0018 | 1.001 | 2.445 | 0.269 | 54274 | True |
| basis_mixture | 22538 | +1258 (+5.91%) | `a1cf3f5279a1` | 0.0000 | 4.1974 | 2.2732 | 2.1218 | 1.9916 | 2.0349 | 2.0303 | 2.0301 | -0.0002 | 1.067 | 2.505 | 0.238 | 61149 | True |
| swiglu_tau_gain | 28352 | +7072 (+33.23%) | `9fb60998dae3` | 0.0000 | 4.1698 | 2.2692 | 2.0704 | 1.9350 | 2.0137 | 2.0165 | 2.0175 | 0.0010 | 0.981 | 3.450 | 0.232 | 79340 | True |
| per_neuron_lowrank_spline | 22130 | +850 (+3.99%) | `7e2a976ddd31` | 0.0000 | 4.1938 | 2.1902 | 2.0348 | 1.9243 | 2.0047 | 2.0072 | 2.0088 | 0.0016 | 1.134 | 2.192 | 0.205 | 37992 | True |
| level_coordinate | 21296 | +16 (+0.08%) | `bc6621af9773` | 0.0000 | 4.1934 | 2.2083 | 2.0307 | 1.9265 | 1.9909 | 1.9916 | 1.9921 | 0.0005 | 1.093 | 2.220 | 0.211 | 52122 | True |

Per-level test loss on text (held-out levels marked *):

| Approach | *-2.50* | -2.00 | *-1.75* | -1.50 | *-1.25* | -1.00 | *-0.75* | -0.50 | *-0.25* | +0.00 | *+0.25* | +0.50 | *+0.75* | +1.00 | *+1.25* | +1.50 | *+1.75* | +2.00 | *+2.50* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_relu | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 | 1.9958 |
| baseline_swiglu | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 | 1.9253 |
| shared_spline_controller | 2.0655 | 2.0593 | 2.0568 | 2.0549 | 2.0540 | 2.0541 | 2.0549 | 2.0561 | 2.0572 | 2.0577 | 2.0573 | 2.0561 | 2.0551 | 2.0546 | 2.0551 | 2.0566 | 2.0594 | 2.0629 | 2.0717 |
| basis_mixture | 2.0286 | 2.0286 | 2.0285 | 2.0285 | 2.0286 | 2.0292 | 2.0304 | 2.0323 | 2.0341 | 2.0349 | 2.0341 | 2.0323 | 2.0305 | 2.0293 | 2.0287 | 2.0286 | 2.0286 | 2.0286 | 2.0287 |
| swiglu_tau_gain | 2.0239 | 2.0209 | 2.0196 | 2.0183 | 2.0172 | 2.0162 | 2.0153 | 2.0146 | 2.0141 | 2.0137 | 2.0136 | 2.0137 | 2.0140 | 2.0146 | 2.0155 | 2.0166 | 2.0180 | 2.0198 | 2.0241 |
| per_neuron_lowrank_spline | 2.0166 | 2.0110 | 2.0091 | 2.0076 | 2.0065 | 2.0057 | 2.0052 | 2.0050 | 2.0048 | 2.0047 | 2.0048 | 2.0050 | 2.0053 | 2.0058 | 2.0067 | 2.0080 | 2.0099 | 2.0123 | 2.0193 |
| level_coordinate | 1.9950 | 1.9929 | 1.9923 | 1.9918 | 1.9914 | 1.9912 | 1.9911 | 1.9910 | 1.9909 | 1.9909 | 1.9909 | 1.9910 | 1.9911 | 1.9912 | 1.9914 | 1.9918 | 1.9923 | 1.9929 | 1.9950 |

## 5. Does the wider balanced schedule change anything?

### Held-out level generalization

Held-out generalization stays strong; it does not get worse with the wider
grid and the outer extrapolation at ±2.5.

- **Text:** every approach has a held-out gap within 0.0018 nats of its
  train-level mean.  `level_coordinate` is almost flat: 1.9909 at level 0,
  1.9921 mean over held-out levels, 1.9950 at −2.5 and +2.5.  The worst
  relative hit is still at the outer point: `shared_spline_controller` rises
  from 2.0577 at level 0 to 2.0717 at +2.5, `swiglu_tau_gain` from 2.0137 to
  2.0241, `per_neuron_lowrank_spline` from 2.0047 to 2.0193.  On the
  interpolation levels the curves are essentially symmetric around 0.
- **Copy:** all levels are 0.0000–0.0002; held-out gaps round to 0.0000.
- Compared with the old 5-level grid (`±1.0` train, `+1.5` held-out), the
  extrapolation stress is now twice as far (`±2.5`), and the held-out gap is
  still at most 0.0018 nats.  So widening the schedule did not weaken
  held-out level generalization.

### Baseline comparison

- **Text, ReLU family: one change.**  `level_coordinate` now beats its
  baseline: held-out mean 1.9921 vs `baseline_relu` 1.9958, a gain of 0.0037
  nats.  In the previous 5-level run it was worse by 0.0245 nats (2.0490 vs
  2.0245).  This is a small single-seed difference, but it is the first
  parametric approach to beat its baseline.  The other ReLU-family
  approaches remain worse than `baseline_relu`: `per_neuron_lowrank_spline`
  2.0088 (+0.0130), `basis_mixture` 2.0301 (+0.0343),
  `shared_spline_controller` 2.0587 (+0.0629).
- **Text, SwiGLU family: still behind.**  `swiglu_tau_gain` gets 2.0175 and
  is worse than its baseline `baseline_swiglu` (1.9253) by 0.0922 nats.  It
  is also worse than `baseline_relu` (1.9958) on this schedule.
- **Raw best:** `baseline_swiglu` stays best at 1.9253.
- **Copy:** still a tie at convergence.  No approach beats its baseline in a
  meaningful way.
- **Training length matters.**  Both baselines improved with the longer
  schedule (`baseline_relu` on text 2.0245 → 1.9958, `baseline_swiglu`
  1.9692 → 1.9253), and most parametric approaches improved too.
  `level_coordinate` improved the most relative to its baseline.  A possible
  reason is that its fixed level function gets a wider range of levels to
  fit, while the context controllers have more parameters and about 6% more
  cost for no gain.
- **Overhead and stability are unchanged.**  `level_coordinate` adds 16
  parameters (+0.08%) and stays the cheapest parametric option.
  Per-neuron spline adds 850 (+4.35%), the context controllers about +6%,
  and `swiglu_tau_gain` +2,848 over `baseline_swiglu` (+11.98%) and
  7,072 over the ReLU baseline (+36.17%).  Text gradient norms stay finite
  and stable (CV 0.16–0.27); on converged copy CV is inflated (about 6–8)
  because the mean norm falls toward zero, while max norms stay finite
  (up to 11.45 at the wider levels, mostly `swiglu_tau_gain`).
- **Determinism and defaults.**  All 14 same-seed re-runs are bitwise
  identical; every activation at level 0 equals its baseline exactly (max
  abs diff 0.0).

**Bottom line (single seed 0).**  With the wider, per-level balanced schedule,
held-out level generalization is unchanged: all approaches stay within 0.0018
nats of the training-level mean even at ±2.5.  On seed 0 only,
`level_coordinate` slightly beats `baseline_relu` on text (1.9921 vs 1.9958).
The 5-seed check below shows that this gain does not hold.  No parametric
approach beats its baseline on average, and `baseline_swiglu` remains the
best raw loss.

## 5b. Multi-seed check (5 seeds, text task)

The three most important configs — `baseline_relu`, `baseline_swiglu`, and
`level_coordinate` — were rerun on text with seeds 0, 1, 2, 3, 4 using the
same wider balanced schedule (3600 steps, 9 training levels, 400 steps each).
Each seed is one training run; determinism was already checked separately.

Held-out mean loss per seed:

| Approach | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | SD | Min | Max | 95% CI of mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline_relu | 1.9958 | 2.0148 | 2.0042 | 1.9989 | 2.0107 | 2.0049 | 0.0079 | 1.9958 | 2.0148 | [1.9951, 2.0147] |
| baseline_swiglu | 1.9253 | 1.9136 | 1.9532 | 1.9403 | 2.0120 | 1.9489 | 0.0383 | 1.9136 | 2.0120 | [1.9013, 1.9965] |
| level_coordinate | 1.9921 | 1.9723 | 2.0753 | 2.0399 | 2.0345 | 2.0228 | 0.0408 | 1.9723 | 2.0753 | [1.9721, 2.0735] |

Paired differences (same seed, lower is better):

| Comparison | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | SD | 95% CI of mean | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| level_coordinate − baseline_relu | −0.0037 | −0.0425 | +0.0711 | +0.0410 | +0.0238 | +0.0179 | 0.0433 | [−0.0358, +0.0717] | 2/5 |
| baseline_swiglu − baseline_relu | −0.0705 | −0.1012 | −0.0510 | −0.0586 | +0.0013 | −0.0560 | 0.0373 | [−0.1023, −0.0097] | 4/5 |
| level_coordinate − baseline_swiglu | +0.0668 | +0.0587 | +0.1221 | +0.0996 | +0.0225 | +0.0740 | — | — | 0/5 |

**Does `level_coordinate`'s text gain over `baseline_relu` hold?  No.**
- On average `level_coordinate` is worse by 0.0179 nats (2.0228 vs 2.0049).
  It wins only 2 of 5 seeds.  Seed 0 was one of its two favorable seeds; the
  0.0037-nat gain was seed noise.
- The spread is large: `level_coordinate` SD is 0.0408, about 5× the
  `baseline_relu` SD (0.0079).  The paired-difference 95% interval
  [−0.0358, +0.0717] includes zero, so the average loss difference is not
  significant at 5 seeds, but the point estimate does not favor
  `level_coordinate`.
- `baseline_swiglu` is clearly best: mean 1.9489, beating `baseline_relu` on
  4 of 5 seeds, with a 95% interval that excludes zero.  It beats
  `level_coordinate` on all 5 seeds.
- Held-out generalization holds across all seeds: for `level_coordinate` the
  held-out gap (held-out mean minus train-level mean) is between −0.0001 and
  +0.0009 nats (mean +0.0004).  The fixed baselines have a gap of exactly
  zero because their loss does not depend on level.
- `level_coordinate` keeps its cost advantage: 16 extra parameters (+0.08%)
  and about 52k tokens/s vs 132k for `baseline_relu`; its slower forward pass
  is the price of evaluating the level function.

Per-seed data: `results/seeds/text__<approach>__seed<seed>.json`; summary:
`results/seeds_summary.json`; script: `run_seeds.py`.

## 6. Reproduction and checks

- All measurements are in `results/*.json`; regenerate the tables with
  `summarize.py`; full run instructions are in `README.md`.
- Multi-seed runs: `python run_seeds.py --task text --approach
  <approach> --seed <seed>` writes `results/seeds/<task>__<approach>__seed<seed>.json`.
- `results/default_equivalence.json`: level-0 max abs difference is 0.0 for
  all five approaches.
- Determinism fields in every result JSON: `determinism.identical = true`,
  with equal parameter hashes, output hashes, per-level losses, and loss
  curves between two runs of the same seed.
- Lean was not touched: `lean/check.sh` and its axiom checks are unaffected.
