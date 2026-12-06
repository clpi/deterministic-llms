# Exact finite additive policy optimization

`pareto_policy.py` supports complete, explicitly declared Cartesian policy domains. Each group contributes exactly one option and an exact vector of nonnegative integer measurements. All coordinates are minimized, and groups combine by addition. The engine produces the nondominated metric vectors, exact counts of tied configurations and compact witnesses for those ties.

This is standard multiobjective dynamic programming with safe dominance pruning. The implementation adds portable checked evidence, bounded partial search, incremental reuse and explicit measurement identities. It makes no claim of a new general optimization algorithm, statistical optimality or a universal policy optimum.

## What is checked

Every stage expands every retained prefix against every declared next option. It then retains a nondominated representative for each metric vector. A discarded prefix is safe because adding the same future option to both a dominating prefix and a dominated prefix preserves their coordinate inequalities. A final route descended from a strictly dominated prefix cannot be nondominated: the better prefix followed by the identical suffix remains strictly better.

For three dimensions the producer accelerates pruning with a lexicographic sweep and a Fenwick minimum index. The certificate checker does not call the solver, expansion helper or pruning code. It independently reconstructs every stage expansion, then checks:

- Each retained vector is the sum of a realizable retained prefix and a declared option.
- Every expanded candidate has a retained coordinatewise-better witness.
- The retained vectors are pairwise incomparable and distinct.
- Every equal-vector alias and its exact configuration multiplicity is retained.
- All groups are closed before full-domain optimality may be reported.
- Domain identities, stage counts, expansion accounting and remaining bounds agree.

The domain must enumerate all its options. A certificate proves closure over that domain; it cannot prove that an omitted real-world method does not exist. Supplying `expected_domain` to the checker prevents a certificate for a different population or option set from being accepted.

## Queries and unsupported couplings

`choose` accepts nonnegative linear upper bounds and a lexicographic order that minimizes every coordinate exactly once. These preserve the dominance argument. Examples include aggregate token caps, error-count caps, abstention caps and integer rewrites of empirical error/acceptance ratios.

Negative coefficients, lower/equality constraints, group interactions, shared-cache effects and nonadditive costs are unsupported. They are rejected when declared. For example, a lower resource bound can make a dominated high-cost option feasible while excluding its lower-cost dominator. The engine therefore does not silently apply its additive pruning theorem to such a query.

The input measurements must actually satisfy the declared additive semantics. Their empirical provenance remains an adapter responsibility.

## Partial search and reuse

`max_expansions` limits newly expanded prefix/option pairs. The solver finishes only whole stages. An incomplete result is labeled `unresolved`, retains the unresolved groups, and reports coordinate lower/upper bounds for completing each retained prefix. Those optimistic coordinates need not be jointly attainable. `choose` refuses an unresolved certificate.

A verified previous certificate can seed a new solve. Only an unchanged group prefix with identical metric names and measurement context is reused. Changing a later group preserves earlier stage proofs; changing population context invalidates reuse. Equal-vector routes remain available through `equivalent_configurations`, with an explicit witness enumeration limit and an exact total multiplicity.

## API and commands

```python
certificate = solve(domain, max_expansions=100000)
verify_certificate(certificate, expected_domain=domain)
choice = choose(certificate, {
    "upper_bounds": [{"coefficients": [1, 0, 0], "maximum": 128000}],
    "lexicographic_minimize": ["abstentions", "errors", "generated_tokens"],
})
```

```sh
python harness/pareto_policy.py solve domain.json certificate.json
python harness/pareto_policy.py check certificate.json --domain domain.json
python harness/pareto_policy.py choose certificate.json query.json
python -m unittest discover -s harness -p test_pareto_policy.py -v
```

The domain schema is `prlm.pareto-policy.v1`, with fields `schema`, `composition`, `metrics`, `groups`, and `context`. Composition is `independent_sum`. Every group has `id` and `options`; each option has `id`, `values`, and an arbitrary JSON `payload`. Context binds dataset, population and other measurement identities. Option ordering is canonicalized; group ordering is part of the declared computation.

## Recovered MATH selective replay

`pareto_math.py` reproduces the separate exploratory CPU experiment from the published primary CPU archive and the unchanged 4,500 selective decisions. The original even-index training population stays unused. Original indices mod4=1 supply calibration125; mod4=3 supply evaluation125.

The domain is 18 fixed selective policies plus abstention per seven public subjects: **19⁷ = 893,871,739 routes**. The fixed query allows at most 1024 generated tokens per calibration question on average, empirical accepted error at most10%, and at least one acceptance. It maximizes acceptance, then minimizes errors, then tokens. Both the subject route and best single global policy are frozen before evaluation receipt outcomes are parsed.

```sh
python harness/pareto_math.py replay \
  out/value/math-primary-cpu-selective \
  out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz \
  /tmp/prlm-pareto-replay

python harness/pareto_math.py audit \
  out/value/math-primary-cpu-selective \
  out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz \
  /tmp/prlm-pareto-replay
```

The regenerated result matches the earlier measured counts: 6,289 expanded pairs, 150 frontier vectors and158 tied configurations. The complete report and independent metric/query audit are in [`math-primary-cpu-pareto`](../out/value/math-primary-cpu-pareto/README.md). `RECOVERY.json` explains that source and evidence were reconstructed from unchanged published inputs after an unrequested scratch reset; source-byte equality to the lost local version is not claimed. No model generations or paid jobs were used in recovery.

The evaluation route accepts43/125 and answers39 correctly; the global comparator accepts38/125 and answers36 correctly. The route spends612.712 mean generated tokens versus527.56, and makes4 accepted errors versus2. That is a measured tradeoff, not dominance across all metrics. The original18-policy statistical confidence correction does not apply to the compositional family.

The new GPU cheap/strong experiment uses this engine through [`cascade_analysis.py`](CASCADE_ANALYSIS.md), with a different frozen domain, split and source contract. CPU replay results are never substituted for that primary GPU comparison.
