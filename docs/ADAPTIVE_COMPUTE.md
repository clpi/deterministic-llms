# Unified deterministic parametric computation

This change extends the architecture harness and the existing incremental
Runtime rather than introducing another inference authority. It is a bounded
executable research reference, not a pretrained checkpoint, certified neural
stability result, or optimized production inference kernel.

## One coordinate field, many computational effects

An Atlas defines named integer lattice coordinates with box and arbitrary
linear constraints; a Frame is the realization of the coordinate field.
A State overlays global, task, context, token, and refinement coordinates;
directions carry their own layer, operation, expert, channel, or parameter
selectors. A direction can jointly modify any of the domains below.
Coordinates and all authored contributions are combined in integer space,
with ties-to-even rounding at the declared selector boundary. The compiler
then validates effective operator ranges. Non-admitted states cannot execute.

- Activation: existing scoped affine/basis programs and restricted recurrent
  gates retain their domains.
- Weights: sparse deltas and fixed rank-one directions with an online scalar
  amplitude. Sparse and factored contributions to one tensor are accumulated
  exactly before float32 realization; parameters remain immutable. No claim
  that these directions are learned or that dense materialization is fast.
- Norm: positive multiplicative modulation after normalization.
- Attention: positive inverse-temperature and signed age bias before causal
  masking.
- Memory: attention age bias; SSM and RWKV decay multipliers; GRU/LSTM
  retention-gate positive powers. These preserve basic gate domains, not
  global recurrent stability.
- Residual computation: independent mixer and FFN gain, including zero.
  Zero suppresses contribution; state transitions still execute.
- Routing: bounded expert count and canonical rank for actively modulated
  MoE. Unmodulated legacy ties retain the original path.
- Precision: deterministic binary-lattice rounding at a layer boundary,
  not lower-precision hardware execution.
- Output: positive normalized readout gain, with tied embeddings preserved.

One compact scalar coordinate can therefore express cross-layer and
cross-operator deformation; anchor-simplex routing is a constraint over
exactly the same coordinates, not an independent subsystem. Convex membership
does not certify all interpolated neural outputs.

## Graph, repair and transactional execution

Frame projection, embedding, each layer transition, and readout are nodes
in the existing Runtime. Layer transitions depend on the preceding residual
and their own previous-token cache. A change to late-layer controls preserves
earlier layer results whenever the projected source is unchanged. Tied
embedding edits invalidate both embedding and readout. Candidate branches
fork the same committed prefix and only publish/return a winning branch.
The canonical changing-state neural semantics remain sequential arch.step.
The original zero-control full and step paths are preserved bitwise on the
tested source cut. Snapshots include source/model identity and replay cold;
older snapshots from another source cut intentionally fail identity checks.

Runtime caches still serialize exact arrays, including complete per-position
attention caches. This intentionally sacrifices physical memory and speed
for executable semantics and auditability. Operator-count differences are
not inferred FLOP, latency, throughput, or memory savings.

## One admission protocol for many proposal laws

An observer returns an exact integer lexicographic objective and optional
integer diagnostics bound to actual captured logits. All proposal mechanisms
use one candidate admission/comparison law:

1. Exact lattice and frame feasibility.
2. Evaluate actual neural transition and a supplied pure observer.
3. Compare objective lexicographically; ties prefer less displacement
   from the initial state, then canonical coordinate order.
4. Keep an immutable receipt and return the selected transactional branch.

Supported proposals are exact-rational local ridge solves, exhaustive active-face
continuous simplex solves (up to eight anchors, rounded to an admissible lattice
proposal), deterministic
pattern search including mass-preserving simplex moves, observed secant
response fitting, explicit feedback over measured layer residual RMS/peak,
amortized affine control (including exact-rational offline fitting), and exact
fixed-point solves of supplied strictly contractive affine maps. The
contraction guarantee is of the supplied real affine map only; rounding or
coupling it to neural dynamics is not a neural stability proof. Proposals
are not admission. The finite budget includes baseline, unique invalid
candidates and valid attempts. Separate evaluator counters distinguish
candidate executions from layer work. Hard verifiers can observe a bounded
deterministic multi-token trajectory instead of a single next-token pick;
the horizon caps the neural work per candidate, and the caller must
independently bound and authorize oracle costs. Receipt verification reruns
the entire declared search with the supplied observer and proposal contract;
it checks same-backend execution, not the external oracle's truth.

## Example

```python
import arch
from activation_runtime import Frame, Session
from adaptive_compute import Axis, Atlas, State, Counterfactual, optimize, pure_observer
from computation_controls import Control
from parametric_activation import Plan, Rule

cfg = arch.CONFIGS["A2"]
params = arch.init(cfg, 31, seed=7)
session = Session(cfg, params)
session.append(1)
atlas = Atlas((Axis("coupled", -256, 256,
    Frame(Plan((Rule("shift", 64, layer=3),)),
          controls=(Control("mixer", -128, 3), Control("output", 64)))),))
observer = pure_observer(lambda token, scores: (int(token % 3 != 0),), "mod3")
state, session, receipt = optimize(
    Counterfactual(session, 2, atlas, observer, "mod3"),
    State((0,)), budget=12)
```

## Qualification

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python harness/test_parametric_activation.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python harness/test_adaptive_compute.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python harness/measure_adaptive_compute.py
```

Source-cut comparison against 9225db1739060a80ada2ca47be89b4ecdd83181a:
30 full forward calls and 150 sequential step rows were bit-identical
for zero controls (10 configurations, three seeds; NumPy 2.3.5).
The existing five test methods and ten new test methods passed locally.
The new suite exercises all operator domains, exact cold replay, scoped
projection, rank-one deltas, bounded multi-token verifier search,
constraint refusal, deterministic optimization, replay and tamper refusal.

The [declared measurement](../out/adaptive-compute/RESULTS.json) covers 30
seed/configuration runs. A random-init local calibration objective improved
in all 30; the hard modulo-three predicate passed only 2/30 both before
and after adaptation. This negative finding matters: parameter search
cannot be assumed to improve discrete reasoning. All 30 chosen paths
matched independent cold evaluation and receipt replay.
The 540 distinct candidate-frame evaluations required 510 layer transitions
vs 2,160 if every candidate executed all four layers (76.4% fewer layer
evaluations), plus 540 readouts and 30 embeddings. This is an operation-count
comparison with a shared prefix, not an end-to-end latency comparison.

An explicitly exploratory follow-up uses wider global activation slope/shift
and residual-mixer directions on three different seeds per configuration.
For the same hard modulo-three predicate, 1/30 baselines and 22/30 selected
states pass, with cold snapshot and full receipt verification for all 30.
This is evidence that state-space design materially affects reachability
under a finite oracle budget; the predicate is artificial, and the wider
atlas was chosen after the narrow-atlas failure. It is not independently
held-out task-quality or pretrained-model evidence.

## Pretrained continuation

The subsequent [pretrained execution implementation](PRETRAINED_ADAPTATION.md)
uses the same coordinate, descriptor and candidate admission laws for actual
frozen Torch model weights. It adds exact suffix reuse, genuine coordinate
gradient proposals, lexical distribution memory profiling and comparative
held-out measurements. The underlying synthetic results are retained here.

## Next closure gates

- Train learned direction atlases and compact controllers across real tasks and
  compare against independently held-out pretrained-model baselines.
- Add genuine differentiable test-time updates and implicit differentiation,
  retaining the common hard admission boundary. Current secants are observed
  derivative-free proposals, not backpropagation.
- Prove invariants across an entire admitted state manifold, propagate sound
  neural error bounds and compile parametric response certificates.
- Replace dense factored materialization and serialized KV history with
  shared blocks, structured operators, fused kernels and hardware-aware
  cost models. Measure wall time and peak memory separately.
- Learn when to escalate and choose proposal laws with actual optimizer
  budget state as another coordinate; current proposal order and budget
  are explicit, fixed declarations.
- Qualify real compiler/proof-checker feedback, frozen checkpoints, multiple
  backends, batched execution, determinism and generalization. No state-of-
  the-art performance or global optimality claim is admitted.
