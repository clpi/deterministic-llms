# Pareto certificate contract and machine-checked scope

`Prlm/ParetoPolicy.lean` is a fresh reconstruction after the scratch reset. Lean4.19.0 cold-builds it together with the complete PRLM package, with warnings as errors. The repository gate checks all35 theorem axiom lists; the new results use no nonstandard axioms. `PARETO-CHECK.log` and `PARETO-PROOF-RECEIPT.json` record this run and the precise source identities.

## Substantive guarantee

The result does **not** assume that the final frontier is globally optimal. It starts from finite, executable local checks of actual stage data:

1. Every retained vector is a member of the complete next-stage expansion.
2. Every expanded candidate has a retained coordinatewise-better witness.
3. Retained metric vectors form an antichain.

`checkStep` computes these properties over finite lists of natural-number vectors. `checkStep_iff` proves that its Boolean acceptance is equivalent to the stated mathematical conditions. A `CheckedTrace` contains one accepted local check for each declared group, with the next stage built from the previous retained vectors and every next option.

`trace_subset` derives realizability in the unpruned full Cartesian domain. `trace_covers` derives coverage of every full-domain combination. `trace_antichain` preserves the final antichain. Together, **`checked_frontier_exact`** proves that membership in the retained final metric image is equivalent to nondominance in the full declared Cartesian domain.

**`checked_prefix_safe`** proves that an accepted partial prefix can be extended by any unchanged additive suffix without losing dominance coverage. **`checked_append`** composes accepted stage certificates, providing the mathematical basis for incremental reuse. These results do not turn an unfinished prefix into a complete-domain optimum.

The resource theorems use nonnegative integer linear upper constraints. `feasible_mono` and `coverage_preserves_feasibility` prove that a dominating witness preserves feasibility under those constraints. **`checked_constrained_minimum`** promotes a finite feasible frontier minimum for a nonnegative linear objective to a full-domain minimum. **`checked_lexicographic_minimum`** does the same for explicitly ordered lexicographic coordinates, matching the query structure used by the Python optimizer.

The hypotheses concerning a minimum apply only to the finite retained frontier. The full-domain conclusion is derived from the checked stage coverage and monotonicity; it is not supplied as an assumption.

Executable negative examples reject an omitted tradeoff, a foreign candidate and a retained dominated vector. A concrete two-group trace is accepted by `decide`, and its global exact frontier is derived through the general theorem.

## Correspondence with Python

| Lean object | Python responsibility |
|---|---|
| `Vector d = Fin d → Nat` | Fixed-length vectors of exact nonnegative Python integers |
| `expand` | Every retained-prefix × next-option combination |
| `checkStep` / `StageValid` | The independent certificate checker verifies realizability, complete dominance coverage and pairwise incomparability |
| `CheckedTrace` | Ordered stage certificates whose expanded inventory is reconstructed by the checker |
| `fullFrom [zero d] groups` | The entire explicitly declared Cartesian metric domain |
| `Feasible` | Nonnegative integer linear upper constraints |
| `LexLE` | The declared lexicographic coordinate objective |

The Lean checker directly evaluates finite properties. The Python checker uses retained-index and coverage-witness arrays, independently rebuilding every expansion; it additionally checks hashes, exact domain identities, tied configuration multiplicities and incomplete-search metadata. The mathematical guarantees agree, but the Python implementation and its JSON parser have **not** been formally refined to the Lean implementation. Actual measurement certificates are checked by Python; this artifact does not claim that all MATH measurements were exported into and checked inside Lean.

The Lean result concerns metric images. Exact tied-configuration counts and enumeration are verified by Python and exhaustive tests, and are not included in the Lean theorem. Numeric correctness of the supplied measurements, completeness of an external real-world policy universe, dependency declarations, answer accuracy, statistical generalization, model execution, latency and billing are outside this proof.

Negative coefficients, lower bounds, coupled resource reuse and other nonadditive effects can invalidate the pruning argument. Python rejects declared unsupported compositions/queries. The user of the finite optimizer remains responsible for supplying an actual independent additive measurement table.

## Reproduce

```sh
cd lean
bash check.sh
```

Use the pinned Lean4.19.0 toolchain from `lean-toolchain`. The gate cold-builds the full package, rejects proof holes and escape hatches, and prints every theorem's axioms.
