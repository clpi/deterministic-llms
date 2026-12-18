# Realized inference and exact policy revisions in one Journal

`harness/journal_inference.py` and `harness/journal_policy.py` close the concrete
storage and admission boundary between the specialized `live_context` /
`live_policy` continuation and the general Runtime. They use the existing
Journal for both historical records and current eligibility. The configured
Actuator remains the single authority for new local execution reservations and
charges. Neither adapter creates another database, cache directory or budget.

## Runnable end-to-end example

```sh
python harness/journal_inference_example.py
python harness/test_journal_inference.py -v
python harness/test_journal_policy.py -v
python harness/test_journal_inference_adversarial.py -v
```

The example creates one exact policy revision, qualifies a bounded observation
request through its current policy, reserves and claims it, invokes an ordinary
`selective_policy.Action` callback once, and settles its exact observed charge.
It publishes the original evidence through the existing ordered-prefix voting
runtime. A policy-query edit withdraws current eligibility until recertification.
Recertification reuses the original optimization stages, and a reopened Journal
replays the same evidence without another callback. The example verifies:

| Quantity | Expected result |
| --- | --- |
| Callback executions | 1 |
| Logical cost in each decision | 2 |
| Total settled physical cost | 2 |
| New cost of evidence replay | 0 |
| Query-only new optimization expansions | 0 |
| Original observation identity | Preserved across policy edit and restart |
| Full Journal storage/event/publication audit | Verified |

The callback is a deterministic local arithmetic control. This is an executed
integration example, not a claim of new model inference or improved accuracy.

## Exact observation identity and current eligibility

`Bridge.configure(event_id, slot, spec)` maps legacy context fact names to
current Runtime node IDs and declares the legacy context nodes, target, action,
invocation, cost unit, bound, interpretation identities and authority guards.
The binding interpreter reads the target's actual declared dependency closure.
Unrelated mapped facts do not invalidate the observation. Missing dependencies,
changed interpretation or withdrawn authority prevent current use.

The legacy action identity and record are preserved byte-for-byte under
`live_context.canonical`, including Unicode, original evidence IDs and raw
sidecars. Its codec source identity is retained separately from the general
Runtime encoding. The current interpretation explicitly identifies both the
answer canonicalizer and verifier. A cached observation remains the same
realized draw, with its original logical cost; it never becomes another vote or
another independent sample merely because it is read again.

`import_observation(..., context=..., source=..., original_interpretation=...)`
accepts a complete legacy observation envelope and its original serialized
context. Supply the decoded persisted JSON representation, for example
`json.loads(live_context.canonical(context.to_dict()))`. The import verifies
action/context binding, shape, cost bound and current interpretation. The
historical source and prior consumed cost remain recorded; the current execution
pool is not debited for work already performed elsewhere.

The old schema did not contain a separate verifier/canonicalizer attestation.
The importer must therefore explicitly supply the **original** interpretation,
under its trusted-source admission contract. The adapter does not infer it from
the present policy. It binds every admitted realization permanently to that
interpretation and codec, for both imported and newly settled observations.
The same raw realization cannot later be relabeled under another verifier or
canonicalizer. This binding is integrity and explicit provenance, not proof
that an untrusted producer used the claimed interpreter.

Current eligibility is a derived view, separate from historical retention.
Returning to the same qualified dependencies can reuse the old observation.
Known work completed under an old context is retained and charged even when
current permission or source interpretation prevents publication.

## New work, uncertain outcomes and durability

The explicit sequence is `prepare` → `claim` → caller's bounded operation →
`settle`. `prepare` atomically records the original request and reserves its
maximum cost in the existing pool. `claim` rechecks the exact action and current
authority through the existing Actuator. A second invocation with the same
identity cannot reserve while the first has outstanding liability. A completed
cached result blocks redundant preparation.

Settlement publishes the realized record and actual resource charge in one
Journal transaction. Logical cost of newly performed work must equal its
reported actual cost. Malformed observations and overruns remain charged and
cannot acquire qualified cache status. A source evaluator failing after
execution does not erase known work. Driver-observed costs and provider effects
retain the Actuator's existing trust and fencing contract.

An uncertain completion retains the full reservation and no reusable result.
It cannot be canceled into free work or silently retried as a concurrent attempt.
Its original worker/fence can later reconcile a known outcome. Identical event
retries return their original results; different request bytes conflict. A
historical retry does not grant a new current permission or execute a callback.

If outcome persistence fails, `SettlementPending.recovery` retains the exact
known outcome and intended charge for retry, while the durable reservation
remains held. Retry settlement without re-executing. A process crash before
durable outcome admission still requires the driver's original outcome or a
provider status query; the adapter cannot reconstruct an unrecorded external
result.

## Policy revisions and replay

`journal_policy.Controller` imports the exact legacy revision schema and can
continue it using `pareto_policy.solve`, `verify_certificate`, `choose`, and the
original `live_policy.graph`. It retains original digest/encoding identities,
all certificate stages, tied choices, independent-sum premises and claim scope.
An unchanged input produces a revision byte-identical to the old file-backed
Controller. The adapter requires no legacy store after import.

Each current policy pointer depends on its live domain, query and authority.
An edit immediately makes an old selection stale. `update` recertifies with
the previous certificate, retaining unchanged-prefix optimization work.
Query-only edits reuse all stages; incomplete capped solves expose no current
selection. `activate` permits rollback only when the current domain/query match
the historical revision. Later revisions and spent resources remain retained.
A racing source or permission edit causes a Journal compare-and-swap conflict
instead of publishing the old result as current.

`Bridge.selective` consumes admitted observations through the existing
`selective_policy.decide` interpreter. It preserves ordered affordability,
thresholds, duplicate-evidence rejection and original cost units. Missing or
revoked evidence required by the consumed prefix produces an unavailable result;
it is not relabeled as a newly executed backend error. Future observations and
unaffordable actions are not read. Publication revalidates the current derived
receipt through `Journal.publish`.

## Qualification and limits

The retained tests exercise original bytes and identities, source edits and
rollback, verifier edits, reimport attempts, revoked dispatch/publication,
late completion, unknown liability, failed durability, overruns, restart,
exact retries, lazy evidence prefixes, exact policy compatibility, capped
continuation and source races. The independent adversarial suite additionally
checks Unicode, changed action manifests, foreign realization keys and source
interpreter exceptions during settlement.

These are trusted local admission adapters. They do not add authenticated remote
connectors, a distributed cut protocol, provider-side idempotency, permission
roots, neural KV equivalence or executable Lean refinement. A declared context
dependency closure and interpretation identity must still be complete and
truthful. Existing HF monetary accounting remains authoritative for the original
jobs; imported historical observations never establish another USD allowance.
