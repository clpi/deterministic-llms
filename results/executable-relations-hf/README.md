# Executable relations: neural evidence and architectural decision

This experiment asks whether actual model-generated programs can maintain a
checked result as data and task semantics change, and whether retaining prior
obligations improves repair beyond equally budgeted current-only repair.

The development result is weak: the amended protocol admits one of six initial
model-generated programs. The independent replay succeeds, but it verifies that
weak result; it does not turn it into a product advantage. The held-out comparison ran under the same immutable producer and model, but
its launcher terminated at the deadline and failed final artifact export. No
held-out result is admitted from the incomplete transport.

## Development observations

| Attempt | Execution and evidence | Model result | Physical calls | Generated tokens |
| --- | --- | ---: | ---: | ---: |
| DEV-v1 | Container startup failed because `python` was not on PATH; worker never started | Not executed | 0 | 0 |
| DEV-v2 | Worker completed; final export exceeded its allowance; partial negative evidence retained | 0/6 accepted | 12 | 4,556 |
| DEV-v3 | Worker and final export completed; independent replay passed | 1/6 accepted | 11 | 4,405 |

DEV-v2 used producer `6b37cd69f79c86ec653c734b4474f54cabf3fcd8` and the
original strict transport protocol. Every model response used an outer Markdown
fence and omitted the originally required `kind`. All six model cells remain
failures under that protocol. The compact archive includes original rows,
complete native traces, score vectors, and exact part/offset provenance. It
explicitly lacks complete results, journals, tokenizer components, and the final
transport index. It is not eligible for complete experiment replay.

The DEV-informed [protocol amendment](../../tasks/EXECUTABLE_RELATIONS_PROTOCOL_AMENDMENT.json)
was frozen before DEV-v3 and before any EVAL generation. It permits one exact JSON
document with an optional complete outer fence, gives direct answers the same
envelope tolerance, and improves public compiler grammar and syntax errors.
Only a missing relational `kind` on the exact declared root shape may be supplied.
It does not extract an object from prose, repair a program, supply an oracle
answer, or hide original text or token counts. Original DEV-v2 scores are not
recomputed under the amended parser.

DEV-v3 accepted ranking. Orders and events failed program-field construction;
access confused input references with intermediate-node references; reconciliation
constructed a valid but wrong computation; eligibility produced an unresolved
execution followed by duplicate JSON keys. Orders, access, and events repeated
their invalid text despite receiving different prompts with explicit compiler
diagnostics. This identifies a proposal-construction bottleneck that retained
obligations alone cannot solve.

DEV-v3 has zero incorrect outputs marked ready, zero unresolved physical calls,
and no unexecuted cells. Its six journals pass storage audit, history replay, and
restart checks. These safety observations accompany only 1/6 accepted coverage;
refusing five tasks is not equivalent to successfully completing them.

The frozen [development gate](dev-v3/GATE.json) requires at least one actual
accepted model program, complete export and replay, no incorrect ready output,
complete call/cell accounting, and no unresolved physical invocation. DEV-v3
passes that infrastructure gate. It is not an accuracy-selection threshold and
does not establish neural repair or generalization.

The [offline cost diagnosis](dev-v3/COST_DIAGNOSIS.md) retains the full cost
picture. Three exact duplicate invalid retries used 1,527 generated tokens and
43.366 provider seconds. The six journals contain 180 copies of eleven original
observation objects; their measured total is 39,796,736 bytes. Existing timers do
not isolate how much non-provider time belongs to each persistence or checking
operation.

A separate [copied-journal storage experiment](dev-v3/payload-spike/README.md)
reduces those files to 3,239,936 bytes, compared with 10,350,592 bytes for per-body
zlib. Exact decoded records, schema, and rowids survive, and materialized legacy
copies pass unchanged Journal audit/replay. Encoding and reading are slower in
the recorded local measurement. This is an offline storage result, with no live
runtime change, neural improvement, or serving-latency claim.

The [bounded local profile](dev-v3/offline-profile/README.md) identifies repeated
JSON validation/encoding as the dominant path in instrumented audit/replay of
two copied journals. It motivates testing immutable validated values and shared
canonical representations. It does not allocate the worker's unmeasured time or
establish the cost of the normal answer path.

## Frozen held-out comparison

<!-- EVAL_RESULTS_START -->

The held-out job [relations-eval-v1](https://huggingface.co/jobs/clpi/6b17899ad4e4160c762050b4)
is terminal, not running. It used producer `97cbc219c347a1391e72ef439aaef3a9ef7b9e7d`, contract
SHA-256 `daac459acb3b68063fcac8b70abad0c975fa24649ef66d9acea44edca29ef646`, and the predeclared 18-contract EVAL
population (144 states per method).

The [provider terminal](eval-v1/PROVIDER_TERMINAL.json) reports ERROR with exit
124. The original [launcher terminal receipt](eval-v1/JOB_END.json) records
child exit -15, launcher exit 124,
`scope_complete=false`, and `artifact_export_complete=false`. Both the body
and final export reached bounded deadlines.

The [observed log tail](eval-v1/LOG_TAIL.json) has 2000 lines,
35 structurally complete artifact envelopes and 0 visible index
envelopes. Structural completeness counts observed begin/chunk/end markers; it
does not establish decoded payload identity, full log coverage, recovered rows,
or independent scientific replay. These are transport observations, not model
scores. No completed, interrupted, or unvisited EVAL cell is inferred from the
absence of a retained row. The full frozen denominator remains 18 contracts /
144 states per model method. No EVAL archive is promoted into the publication
catalog without independent validation.

The settled hardware-only campaign upper bound is USD 27.46
under the USD 30 authorization (not an invoice). No new neural generation was
submitted to produce this disposition.

The transport now emits bounded recovery catalogs before bulk parts and
supports exact selected-file recovery without a terminal index. This changes
future launchers only; it cannot manufacture missing catalogs for this
historical run. See [recovery contract](eval-v1/RECOVERY.md).

<!-- EVAL_RESULTS_END -->

The [experiment contract](../../tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json)
contains six authored families: orders, access, events, reconciliation, ranking,
and eligibility. Each EVAL contract has an initial state, six data changes, and
one explicit semantic revision. Three held-out parameter variants per family
give 18 contracts and 144 states. These are unseen variants of authored families,
not independent discovery of new task domains.

All four model methods make independent physical calls through the same pinned
Qwen2.5-Coder-7B-Instruct weights, original tokenizer/chat template, batch-one
Idol selector, and quantized greedy rule with zero auxiliary weights:

- `direct_cache` generates the current answer, with exact public-request caching.
- `synthesize_once` generates a reusable program at each explicit contract
  revision and cannot request repair merely because data changed.
- `current_only_repair` uses the same program interface and retry limits but
  checks admission only against the current case.
- `retained_repair` also requires acceptance on retained source cuts under the
  same contract.

A handwritten independent oracle is the zero-model-call control. There are two
initial attempts per contract revision and three repair attempts per data
snapshot. Program outputs may use up to 1,536 generated tokens; direct answers
may use up to 768. All failed attempts, prompt tokens, generated tokens, and
measured wall times are retained. Output-length differences are part of measured
cost, not a reason to credit equal-cost claims.

The primary endpoint is a completely correct eight-state trajectory. Descriptive
paired bootstrap intervals resample whole contracts, not individual updates.
The source checker fully solves the reference task, so this experiment cannot
establish cheap verification for arbitrary production work. Default runtime
repair checking and separately measured cold audits also incur real work.

## What was proved and what was measured

The [proof contract](../../docs/EXECUTABLE_LEARNING_PROOFS.md) describes 25 public
Lean theorems over arbitrary program, case, and result types. They establish
acceptance on retained obligations, known-refutation exclusion, explicit unknown
handling, and a finite elimination bound for an explicit finite candidate pool.
The development also proves a concrete counterexample to universal correctness
from finite retained examples. It is not a refinement proof for the Python
implementation or a bound on unrestricted model proposals or spending.

The [independent verifier](../../harness/verify_executable_relations.py) recomputes
the benchmark population, reference answers, scores, trajectory comparisons,
physical invocation accounting, original tokenization, retained native vector
choices, and journal admission history. It opens copies of the retained databases.
It checks the actually imported replay implementation against the producer's
source hashes and verifies every producer file's path/blob membership in the
pinned Git commit. Neural forward passes are not reexecuted during offline replay.

The first DEV-v3 replay exposed a metadata interpretation bug. The GitHub tree
endpoint returned the queried commit SHA in its `sha` field, which the launcher
recorded as `git_tree`. The verifier now accepts only the independently resolved
root tree or exactly that already-pinned commit identifier, then checks every
path/blob against the actual tree. Both recorded and resolved identifiers appear
in the report. The original evidence and failed first replay remain retained;
no model output, task, checker, or scoring rule changed.

Adversarial implementation controls exposed and corrected absent-input capture,
publication retention, inference-namespace identity, staged checker source-cut
capture, and final-attempt deadline handling. Independent verifier controls reject
history-consistent corpus erasure, source substitution, malformed native bindings,
and changed cost/cell inventories. See the
[adversarial review](ADVERSARIAL_REVIEW.md) for exact scope and limitations.

The amended implementation passed all 102 local Python test scripts and the cold
Lean gate. A CI-only assertion compared a floating-point deadline to an exact
integer; its assertion now permits a one-nanosecond numerical tolerance without
changing the launcher or its absolute deadline. Publication replay is a separate
gate using the retained artifacts and immutable producer source.

## Evidence and reproduction

The source is immutable across DEV-v3 and EVAL. Original raw programs and
inference metadata remain available inside the content-addressed evidence
packages. The [publication catalog](PUBLICATION.json) binds complete and partial
negative runs to exact archive manifests. Archive parts reconstruct the original
ZIP bytes; file inventories reject additions, omissions, traversal, and corruption.
Partial-negative verification never counts as a complete experiment replay.

Use the publication verifier from this checkout to reconstruct the archives and
run offline replay. It restores the declared producer source in an isolated
subprocess; future edits to current runtime files do not silently change the
historical experiment's meaning. The workflow fetches the literal producer commits
needed by shallow CI checkouts before invoking that verifier.

With the pinned replay dependencies from `.github/workflows/check.yml` installed:

```sh
git fetch --no-tags --depth=1 origin 97cbc219c347a1391e72ef439aaef3a9ef7b9e7d 6b37cd69f79c86ec653c734b4474f54cabf3fcd8
python harness/verify_executable_relations_publication.py verify --catalog results/executable-relations-hf/PUBLICATION.json --output /tmp/executable-relations-verification.json
```

## Resources and interpretation

[BUDGET.json](BUDGET.json) retains every new provider job ID, including startup
and export failures. The standing aggregate authorization is USD 30. The amended
experiment has a USD 3.75 ceiling inside a conservative combined campaign cap of
USD 28. Terminal bounds use the full provider created-to-finished lifetime plus
120 seconds, rounded upward at the declared hardware rate; active runs retain
their full reservations. These are conservative hardware accounting bounds,
not invoices or a claim about the account's current credit balance.

Successful reuse may amortize synthesis over many inputs. A correct ordinary
program generated once can earn the same benefit. Retained learning must justify
its extra checking and persistence costs through better repair, fewer regressions,
or reliable lifecycle behavior against that stronger baseline. This report makes
no universal-correctness, frontier-model-superiority, novel-priority, or
orders-of-magnitude product-performance claim.
