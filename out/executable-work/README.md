# Executable work qualification

The complete local workload is in [RESULTS.json](RESULTS.json). It binds the
exact implementation bytes used by its run and retains both favorable and
unfavorable comparisons. The programs and provider callbacks are explicit
deterministic fixtures; there was no fresh neural inference in this run.

| Measurement | Observed result |
| --- | --- |
| Domains | Procurement totals/budget admission; release-aware sequential scheduling |
| Novel source updates | 256, split equally across the two domains |
| Main snapshots checked against independent imperative references and cold Runtime | 258/258 equal |
| Main proposals versus full-request exact-cache fixture calls | 2 versus 258; 129x callback ratio |
| Complete lifecycle including contract re-admission and global changes | 3 versus 261; 87x callback ratio |
| Conventional programs supplied upfront | Zero provider calls |
| All-input change | All ten inputs changed; both answers changed; zero new proposals |
| Restart, replay, storage audit and current publication | Passed |
| Resource accounting | Nine fixture units spent, zero held; includes re-admission |

The measured p50 update duration is about 0.229 seconds per two-domain update
step, including durable commits, current checkers, independent references and
explicit cold audits. This is a local qualification workload, not an estimate
of model latency. Direct imperative arithmetic is much faster here: the
report retains that baseline and does not convert callback ratios into speedups.

## Reproduce

```sh
python harness/executable_work_examples.py
python harness/test_executable_program.py -v
python harness/test_executable_work.py -v
python harness/test_executable_work_provider.py -v
python harness/test_executable_work_examples.py -v
```

The new focused suite contains 60 tests: 14 compiler controls, 27 product and
recovery controls, 14 model-interface controls, and five example/comparator
controls. Model-interface tests use a deterministic LM-shaped implementation;
they exercise the same encode/generate/decode call path and preserve raw token
evidence, without claiming a neural model produced a successful program.

## Qualified source and gates

The integrated executable source is
`4fcb828dfba2344a324bf12463a4fa7af57f0343`, including the native Idol/Hugging Face
integration landed on `master` at `d2d815ddf426d6f0599dff587f6e3e367a1592a0`.
[GitHub Actions run 47798461080](https://github.com/clpi/deterministic-llms/actions/runs/47798461080)
passed both jobs on that head: **90/90 Python evaluator scripts**, the immutable
historical Hugging Face audit and scoring replay, and the cold Lean/replay gates.
Local focused tests, the cold Lean gate, historical verification and CLI checks
also passed. The final evidence commit changes only this documentation and
qualification records; it does not change the qualified executable source.

- [Validation receipt, environment and gate scope](VALIDATION.json)
- [Source commit/tree and 359 selected SHA-256 identities](SOURCE.json)
- [Full Python CI log](all_python.log.gz) and [Lean CI log](github_lean.log.gz)
- [Local cold Lean log](cold_lean.log.gz), [historical/scoring log](historical_and_scoring.log.gz),
  and [replay controls](replay_controls.log.gz)
- [Zero-token-budget CLI initialization, fixture answer and storage audit](ZERO_BUDGET_CLI.json)

The receipt binds the compressed and uncompressed log hashes. Historical
inference results and scoring implementations remain unchanged. Their successful
audit checks retained evidence; it does not establish a new neural result for
the executable-work layer. Existing Lean proofs likewise do not constitute a
complete refinement proof of the new Python product API.

## Boundaries

A current result must pass the separately registered task checker. This is
per-result qualification, not a proof that a generated program is correct for
all possible future inputs or that a checker perfectly captures prose intent.
The expression language is the existing bounded exact-rational subset.
Dependency tracking discovers executed reads, including absence and branch
changes; it does not infer hidden dependencies in arbitrary Python callbacks.

The model can propose a program but cannot choose the checker or read its
private parameters. The shared execution protocol retains actual rejected work
and uncertain liabilities. Local atomic claims are not a remote provider's
exactly-once guarantee. The [architecture and public API](../../docs/live-incremental/EXECUTABLE-WORK.md)
document supported use, comparative prior work and the next empirical boundary.
