# Structural specialization: measured qualification

This bundle qualifies automatic compilation of ordinary residual expression
programs into the existing incremental factor engine. It was first measured
with the joint decision branch at `a026f57` and retained-search master
`cb0391e`, then reconciled with the completed PR18 integration at
**`571c8dfbf29ec0365904f95f4be86589bcb4edad`** before publication. All twelve
measurement source hashes remain identical after reconciliation. The new
Journal admission and modeled-resource settlement fixes are preserved.

The complete machine-readable measurements are in
[measurements.json](../../results/structural-search/measurements.json).
[QUALIFICATION.json](QUALIFICATION.json) binds current source hashes and the
gate sequence. [MANIFEST.json](MANIFEST.json) binds the files in this bundle.
The [architecture document](../../docs/live-incremental/STRUCTURAL-SPECIALIZATION.md)
specifies the API, observer law, fallback behavior and proof boundaries.

## Frozen Hugging Face DEV program

The input is the unchanged scalar DEV expression program emitted by
`residual_examples.load_hf_dev`. The compiler derives seven local factors; the
user supplies no independent-sum declaration or precomputed optimization table.
The original archive is verified before use. Selection uses the admitted even
DEV population. The archive integrity check can inspect retained TEST evidence;
no TEST result is used to select the policy.

| Quantity | Recorded result |
|---|---:|
| Original finite configurations | 114,415,582,592 |
| Local compiled factors | 7 |
| Local rows interpreted | 266 |
| Factor input rows scanned | 266 |
| Join pairs visited | 6,048 |
| Internal tradeoff rows | 418 |
| Feasible public frontier vectors for the scalar query | 1 |
| Compilation and installation | 0.103 s |
| Construction and selection | 0.940 s |
| Independent certificate verification | 18.395 s |
| DEV selected score | 80,309,499 |
| Selected route | `strong_only` in every subject |
| Selected DEV tokens / errors / abstentions | 321,237 / 24 / 9 |

The finite objective value and original canonical choice are exact. The three
time columns measure different work and must not be collapsed into a claim of
subsecond end-to-end certification. Original archive admission took another
11.638 seconds. Timings are observations from this environment, not a hardware
independent guarantee. The full measurement campaign took 244.074 seconds.

The previous general residual measurement in
[out/residual-search](../residual-search/README.md) ran for 35.178 seconds and
left 55,743,011,433 configurations unresolved. The new result closes the same
scalar program through a derived structural specialization. This comparison
does not claim a speedup over every specialized optimizer: the earlier
independent-sum and scoped-factor implementations already solved the declared
HF factor domain. The new capability is deriving that optimization law from
the ordinary program and checking its connection to current sources and the
original public selection semantics.

A second compilation uses the three original public coordinates without the
scalar query's constraints. It reproduces **all 418 frozen frontier vectors,
their canonical assignments and equal-vector counts**, using 266 local rows
and 6,048 pairs. Construction took 1.543 seconds and independent verification
28.630 seconds. Its unconstrained token-first selection is the all-abstain
point; that is separate from the constrained scalar query's all-strong result.

Changing the native frontier's preference caused **zero local factor rows and
zero pair visits**. Selection still takes time: the measured public selection,
receipt construction and validation took 1.257 seconds, and independently
rechecking the complete certificate took 30.814 seconds.

## Interacting problems, independently checked

The same compiler/engine runs these signed coupled graph fixtures. Their
expected solutions come from a separate column-state dynamic program, checked
against exhaustive enumeration on smaller grids. These are deterministic
synthetic qualification cases, not empirical model results.

| Instance | Full assignments | Local rows | Pairs | Solve | Independent check | Exact cost |
|---|---:|---:|---:|---:|---:|---:|
| 40-variable binary chain | 1,099,511,627,776 | 236 | 848 | 4.539 s | 5.062 s | −291 |
| 3 × 8 binary grid | 16,777,216 | 196 | 11,888 | 3.416 s | 4.661 s | −214 |
| Renamed 10-variable chain | 1,024 | 56 | 1,012 | 0.435 s | 0.457 s | −68 |

Each baseline and correction passed standalone certificate verification and
canonical equality with a cold Runtime reconstruction. The separate oracle
test suite also compares 120 small models against direct enumeration:
4,692 complete assignments and 2,275 eligible assignments. Cases include
signed rational arithmetic, actual factor interactions, more than three public
coordinates, protected equality channels, nonlinear local expressions,
nonmonotone bounds and arbitrary JSON option order.

## Incremental repair and interrupted construction

A single changed unary source on the 40-variable chain reinterpreted two local
rows, visited **68 pairs**, and rebuilt 7 of 157 tree nodes. Construction took
0.278 seconds, followed by a 4.534-second full independent check.

A single local source correction on the grid reinterpreted four rows, visited
**4,680 pairs**, and rebuilt 5 of 121 tree nodes. Construction took 0.248 seconds,
followed by a 4.609-second full independent check.

HF corrections show the limit of tree reuse. Each hypothetical `+1` token edit
reinterpreted only one 38-row factor, but still changed high-level combinations:

| Corrected subject | Rebuilt tree nodes | Pair visits | Cold pair visits |
|---|---:|---:|---:|
| Algebra | 3 / 13 | 5,422 | 6,048 |
| Intermediate Algebra | 4 / 13 | 5,880 | 6,048 |
| Precalculus | 4 / 13 | 5,904 | 6,048 |

All three results agree with the original independent sequential frontier
solver and with cold reconstruction. These edits are counterfactual tests;
they do not overwrite or requalify the frozen observed token counts.

Increasing a root pair cap from 16 to 32 reused the original 16-pair prefix and
visited 16 new repair pairs. Default repair checking also visited all 32 pairs
in a reference reconstruction: **48 executed pair visits**, not 16. The result
correctly remained partial. The bridge commits only a budget delta before
evaluation, avoiding duplicate hidden execution in a staging Runtime.

Source withdrawal remains unknown. Dense or opaque programs return an explicit
fallback and continue through the original retained residual search. Durable
tests cover atomic configuration/budget/source updates, a fresh Journal
restart, current-head fencing, cold equality and independently audited storage.

## Checks and proof strength

The local full gate passed **75 / 75 Python scripts in 532.05 seconds**. That
run included the 13-case structural oracle suite; a subsequent focused run
adds the direct unchanged-HF-AST regression, bringing that suite to 14 cases.
After the concurrent integration landed, a further 12-script gate rechecks the
changed joint/live/Journal/historical APIs together with all three structural
test suites. The integrated Lean gate covers **20 roots and 235 axiom checks**.
The final PR's fresh CI runs all **80 current Python scripts**. The qualification
record distinguishes the original full run, supplemental run and final
integration checks rather than relabeling old logs as a fresh complete run.

Focused structural checks include:

- 14 compiler/schema/source/coherence tests;
- 14 independent oracle and direct HF tests;
- 8 durable/currentness/certificate-tamper tests;
- the existing 22 factor-policy and 9 HF factor-cascade tests;
- the integrated 29 joint-decision and 21 recorded live-decision tests.

A strong negative control constructs two locally replayable factors that use
contradictory values for the same source. It rebinds the program, plan, nested
receipts and hashes so the chosen assignment still evaluates consistently.
The global certificate checker rejects the contradictory observation cut.
Other negative controls cover lost canonical ties, missing nodes and factors,
rehashed compiler plans, replaced computed tables and stale evidence.

The Lean gate passed with warnings as errors, forbidden-mechanism scans and a
complete theorem axiom census. `Prlm.FactorPlan` contributes **39 checked
theorems** in addition to the integrated existing search/factor proofs. The
strongest results reconstruct original compatible source choices, establish
exact source sums, derive global coverage from local checks, and lift a
root-local feasible public-frontier/canonical-rank check to all source choices.
The final cover is not supplied as an assumption.

The formal model is integer finite relational semantics. It does not refine
the Python implementation, exact-rational arithmetic, AST locality analysis,
tuple-to-rank mapping, source authenticity or Journal implementation. General
NNF/three-valued predicate lowering is checked executably; the formal choice
theorem uses monotone cap conjunctions plus predicates on protected coordinates.

## Historical evidence and limits

Both historical HF command entry points remain supported. The landed
integration converges them onto one reviewed-source verifier, and the complete
historical audit/scoring command is rerun after reconciliation. The original
scientific manifest and frozen outputs remain unchanged; historical
code-dependent analyses run against commit
`578aab0bb86667ef5bab2351d87747887dd9befb`. New implementation qualification is
recorded here instead of being retroactively attached to those old results.

No new model inference or paid job was run. The selected HF route remains the
frozen all-strong optimum. The existing failed generalization, seed-reuse and
replay controls are preserved. This work establishes optimization and evidence
maintenance capabilities, not improved future accuracy or a new model SOTA.

Exactness is limited to the declared finite domain and admitted sources.
Separator width and frontier size can still be exponential. The specialized
public view preserves one canonical representative per metric vector; it does
not enumerate every tied candidate ID. Independent verification currently
costs substantially more than construction on the HF frontier, and source
edits near the root can still require most join work.

Reproduce from this source revision:

```sh
python harness/measure_residual_factor.py
python harness/test_residual_factor_compiler.py
python harness/test_residual_factor_oracle.py
python harness/test_residual_specialization.py
python harness/check_python.py
bash lean/check.sh
python harness/verify_historical_cut.py --audit --scoring
python harness/verify_hf_reviewed_cut.py --audit
```
