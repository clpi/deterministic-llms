# Parametric activation operators and versioned neural inference

Status: bounded executable reference, integrated into the architecture harness.
This is not a trained, pretrained-scale, production-kernel, or universal
performance qualification. It adds internal parameterization without changing
the old affine output preference law or the historical results.

## Semantics

For every admitted activation site, a fixed baseline function is a specialization
of an extensible operator. The first implementation takes integer coefficient
ticks (1/256), composes all matching deltas in integer space, and evaluates

    z = (1 + slope) x + shift
    A(x) = (1 + gain) baseline(z) + linear*z
           + relu*max(z,0) + tanh*tanh(z) + hinge*max(z-knot,0)

Zero delta calls the original function directly. Inactive basis functions
are not evaluated. Shared coefficients stay scalar; only genuinely different
feature groups require arrays. Rule order is irrelevant. Intersect global,
layer, named operation, expert, and half-open channel selectors; overlapping
rules add rather than overwrite. Selectors matching no site, unsafe aggregate
values and out-of-range coefficients fail closed. Sigmoid, tanh and softplus
gates used in recurrent or SSM state updates admit only the bounded affine
preactivation, retaining the baseline mathematical output domain; floating-point
underflow is not excluded. Attention softmax and normalization are independent
structural operators and are not replaced by this activation family.

All ten existing configs share these dispatch points: GELU/SwiGLU/experts,
RWKV channel and time mixing, SSM convolution, output and time-step gate,
GRU gates/candidate, and LSTM gates/candidate/state. Both `full` and `step`
use the same site implementation. For changing schedules the canonical
forward definition is sequential `arch.step`, not a batched forward with
incompatible parameter history.

A frame consists of activation rules and sparse float32 weight deltas,
also expressed as integer ticks. Shared source weights are immutable. Weight
edits are summed before casting and applied to copies only of the affected
arrays. Do not confuse the representable deltas with arbitrary meaningful
semantic directions: those must be learned and independently validated.

## Existing dependency authority

The current runtime extends this design with layer-level dependency nodes and
additional operators; see [unified deterministic adaptation](ADAPTIVE_COMPUTE.md).
The qualification below describes the original token-level implementation.

`Session` binds model/config/source/backend identity, tokens and realized
frames in the existing `Runtime` as versioned facts. Each step depends on
its token, its exact frame, immutable model cut, and the preceding state.
The current cache is an exact-byte representation of the actual state and
logits; no reconstructed cache from an imported snapshot is trusted. Restore
checks identity, schedule schema and token/selector domains, then replays cold.

- Prospective: replace the default frame for future tokens with `set_next`.
  Historical steps never read that default.
- Retroactive: `revise(start, stop, frame)` changes the half-open interval,
  repairs downstream dependent steps on a fork, and publishes only after
  all affected steps succeed. It preserves the observed token history.
- Joint: any realized frame can carry both activation and weight edits.
- Context-conditioned: a finite token-conditioned policy can realize frames
  deterministically. Its fitting objective is evaluated over a declared finite
  pool on calibration data only. The structure is deployable in generation,
  not just a post-hoc logit edit.

The reference stores complete state per position, so attention KV storage is
quadratic in context length. Work accounting counts evaluator calls, not FLOPs
or latency; Runtime forks and serialized states cost real time and memory.
A bounded compiled-frame cache avoids reapplying the same rule compilation.
A production implementation should use structural shared KV blocks, per-layer
dependencies, and specialization of inactive operators. No speed claim follows
from fewer step calls.

## Determinant and proof boundary

For a captured integer base row, existing PRLM named axes are additive.
The decision is the maximum exact integer score with the lowest token ID
on a tie. A strict winner has a positive margin. See `Prlm.Core`.
`certify_box` implements the tie-aware condition of
`Prlm.Robust.interval_box_iff`:
for every rival j, its upper displacement minus the chosen token's lower
displacement must not exceed the original gap, minus one if j has the
earlier token ID. This computes the exact robust result for a declared
integer box; independently proving actual neural changes lie inside it is
a separate obligation. `unchanged` measures the actual score displacement
after evaluating both rows; it is not a pre-forward skipping algorithm.
No proof of floating-point operator refinement, cross-backend equivalence,
or useful interval propagation through nonlinear layers is asserted here.

## API

```python
import arch
from parametric_activation import Plan, Rule
from activation_runtime import Frame, Session, WeightEdit

cfg = arch.CONFIGS["A2"]
p = arch.init(cfg, 37, seed=7)
base = Frame()
strong = Frame(Plan((Rule("shift", 71), Rule("slope", -43, layer=1))),
               (WeightEdit("emb", 0, 32),))
s = Session(cfg, p)
s.append(1, base)
s.append(9, base)
s.set_next(strong)  # prospective: original prefix is frozen
s.append(4)
s.revise(1, 2, strong)  # retroactive: original tokens, repaired state
pick = s.pick()
snapshot = s.snapshot()
assert Session.restore(cfg, p, snapshot).scores() == s.scores()
```

`activation_fit.Policy` and `generate` expose token-conditioned inference;
`fit` selects over the supplied finite candidate policies with integer hinge
and canonical tie ordering.

## Qualification

Run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python harness/test_parametric_activation.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python harness/measure_activation.py
```

The new test script is discovered automatically by the repository's existing
`harness/check_python.py` CI gate. The declared qualification
[`tasks/ACTIVATION_CONTRACT.json`](../tasks/ACTIVATION_CONTRACT.json) and its
[measured results](../out/activation-runtime/RESULTS.json) are kept separate
from all historical experiment contracts.

30 runs (10 architecture configurations, 3 seeds) repaired two suffix steps
with the preceding three retained, and bitwise agreed with independently
computed sequential cold logits. The largest full vs incremental logit
difference was 5.25e-6; those paths are **not** asserted bit-identical.
Six of 30 winning tokens changed under modulation. Local comparison against
the base commit also matched 30 baseline full calls and 150 baseline step
rows bit-for-bit. Unit tests cover each activation site, scope composition and
refusals, prospective vs retroactive state, weight edits, restore mismatch,
deterministic generation and exhaustive small-domain integer box checks.
Local environment: NumPy 2.3.5, one BLAS thread; JAX and Lean unavailable.

In the bounded artificial-teacher experiment, held-out errors out of 24 are:
fixed 1, static global 4, static hierarchical 1, conditioned 0, and joint
weight+activation 0. The teacher is an explicitly included conditional
candidate, so this demonstrates exact finite selection/replay under an
in-model control, **not** independent capability or generalization improvement.
The static global regression is retained. These results do not establish
speedup, a neural training advantage, or real-world quality gains.

## Remaining scientific/engineering obligations

1. Jointly train a pretrained-scale or newly trained model across declared
   distributions of parameter configurations, against fixed and learned
   activation baselines and independently held-out tasks.
2. Replace token-level snapshots with operator-level structural sharing,
   sound parametric interval/affine bounds, specialization and fused kernels;
   validate both absolute latency and memory against ordinary inference.
3. Add richer bounded function bases and context-dependent controllers;
   attention, norm, precision, routing and graph structure should converge
   on the same parameter/dependency protocol rather than separate knobs.
4. Machine-check refinement from the concrete captured integer decision to
   the existing proofs, extend neural operator error certificates, and test
   different runtimes, batch schedules, hardware, and actual checkpoints.
