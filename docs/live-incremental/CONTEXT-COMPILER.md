# Live context compilation

`harness/context_compiler.py` compiles admitted context artifacts into an exact,
currently qualified input for PRLM's existing `gpu_gen.LM.generate` interface.
It uses the existing Runtime and finite Controller. It introduces no second
source store, cache, provenance system or optimization certificate format.

## Semantic contract

A layout is a complete ordered selection of context items. An item declares:

- Text and exact additive objective contributions.
- Obligations it covers.
- Items that must also be selected and items it excludes.
- Current tri-state permission/evidence guard roots.
- Canonical source-value bindings for an admitted derived artifact.
- Other items whose qualifications it inherits.

A layout is eligible only when every selected item's qualification is established,
all dependencies/exclusions and required obligations hold, and the exact encoded
whole prompt plus reserved output fits the declared model window. Unknown guards
or changed source bindings leave an otherwise feasible layout unknown. Denied
guards and violated hard constraints establish ineligibility.

Eligibility precedes optimization. The existing Controller computes a Pareto
frontier over exact token count and the declared item metrics, then selects using
its exact weighted or lexicographic preference. These item metrics are supplied
premises; an assigned relevance or quality score is not a measured model outcome.

The candidate domain consists of the supplied layouts. A cap in layout expansion
retains an exact omitted count. A separate demand cap retains unevaluated IDs.
Either omission prevents an exact full-domain optimum/infeasibility claim. The
compiler never infers that a truncated layout prefix covers every useful prompt.

## Whole-prompt encoding

Separate fragment counts are insufficient for tokenizers with boundary merges.
The renderer constructs the entire prompt, including the exact prefix, separator,
and suffix, and the registered tokenizer encodes that whole string. The resulting
token IDs are retained in the packet consumed by generation.

Each item has separate text and qualification nodes. Each layout has separate
render, tokenization and eligibility nodes. Capacity, preference, permission and
source-support changes can therefore retain existing text/token work. An item
text change invalidates the layouts that read that text. Reconfiguration handles
shape changes explicitly; it stages the complete configuration and admits one
Runtime transaction, avoiding a half-installed compiler.

Tokenizers are trusted pure registered interpreters under an explicit ID/version.
Registration alone does not prove their implementation. At the generation seam,
the actual LM's encoder must reproduce the selected token IDs, and its complete
`inputs` identity must equal the packet's model identity.

## Source-bound variants

A stored summary is an admitted artifact. Its source bindings map source keys to
SHA-256 of their canonical JSON **values**. The qualification node reads those
sources through Reader with evidence observation. Missing or changed values make
the artifact unknown. Equal-value re-admission can preserve its value validity
while renewing its supporting receipt.

`inherits` follows the referenced item's current qualification. At admission,
its inherited source bindings and guard roots are also copied into the child's
own requirements. Updating the parent's source binding cannot silently refresh
an existing summary: the child retains its original source-value commitment.
Replacing an old guard in the parent likewise does not erase the child's old
permission dependency. Explicitly admitting an updated child can replace these
commitments, under the admission caller's authority.

This binds an artifact to its declared inputs and current permission checks. It
does not prove the semantic fidelity of a human or model-produced summary. Such
qualification must be supplied by an additional tracked interpreter or evidence
guard. A derived summary implemented as a pure registered computation can use
that computation's ordinary input dependencies instead.

## API

```python
import context_compiler as C
import incremental_runtime as R

registry = C.install(R.Registry())
tokenizer = C.register_tokenizer(registry, "model-tokenizer", "pinned-version", encode)
runtime = R.Runtime({"source": source, "may-use-source": True}, {}, registry)
compiler = C.Compiler(runtime, namespace="assistant")

items = {
    "question": C.item(question, {"benefit": 0}, covers=["task"]),
    "full": C.item(source["text"], {"benefit": 5}, guards=["may-use-source"],
                   bindings={"source": C.value_digest(source)}),
    "summary": C.item(summary, {"benefit": 3}, inherits=["full"]),
}
space = C.layout_space({
    "question": [["question"]],
    "evidence": [[], ["full"], ["summary"]],
}, order=["question", "evidence"], max_layouts=100)

compiler.configure(
    space, items, metrics={"benefit": "max"}, tokenizer=tokenizer,
    model=lm.inputs, context_window=8192, output_reserve=1024,
    required=["task"],
    frame={"prefix": "", "separator": "\n\n", "suffix": ""},
    preference={"mode": "lexicographic", "order": ["benefit", "tokens"]},
)
certificate = compiler.solve()
packet = compiler.packet(certificate)
item = compiler.generation_item(certificate, lm, mode="greedy", max_new=1024)
# item has LM.generate's actual (prompt_ids, mode, seed) shape.
# Dispatch/reservation belongs to the effect driver, not context compilation.
```

`C.layout_space` returns the existing `incremental_policy.CandidateSpace`.
Applications with their own retrieval/candidate-generation procedure may supply
that type directly, using `{"items": [ordered IDs]}` as each candidate. Its
`total_configurations` and `unresolved_count` preserve declared coverage.

`update_item` updates a declared artifact; adding/removing item or layout IDs
requires `configure`. `set_limits` changes the model window, output reservation,
or required obligations. `reweight` changes preference. `audit_cold` delegates to
the Controller's independent cold runtime interpretation.

`compiler.selection_key` names an ordinary tracked selection root. It reads every
declared candidate, including previously denied and unselected alternatives, and
the current policy, preference and metric bounds. Its `exact`/`partial`/`unknown`/
`infeasible` result contains the current selected ID, frontier, completeness,
unresolved IDs/count and selected packet. Both this root and the Controller use
`incremental_policy.select_qualified_rows`; the certificate verifier retains its
independent dominance/selection implementation. Downstream execution guards must
bind this current selection, since an old selected packet may remain eligible
after a better alternative becomes available.

Guards are graph roots returning exactly `True`, `False` or `None`. A Knowledge
query can feed a registered guard that explicitly maps its four-valued truth and
coverage into that contract. The compiler does not guess how a domain should
interpret contradictory evidence.

## Emission and execution boundary

The Controller certificate is an **administrative object** containing the entire
Runtime snapshot, including candidates that may be denied or unselected. It must
remain within the trusted computation boundary. `packet` emits only the selected,
currently eligible prompt, token IDs, model/tokenizer identities, selected item
IDs, covered obligations and result qualifications. It excludes the complete
snapshot and unrelated content.

`generation_item` revalidates the current certificate before and after invoking
`lm.encode`, checks the full model identity, compares exact IDs, validates
mode/seed, and requires a positive `max_new` within the reserved output capacity.
It returns the tuple expected by `LM.generate`; it never calls generation or a
remote provider. Actual invocation must carry the same validated `max_new` and
use the actuator/provider protocol for resource claims and revocation fencing.
The compiler cannot make a subsequent remote effect atomic with a local read.

An unrelated admitted mutation also makes the administrative certificate stale;
calling `solve` again renews the coherent cut while reusing unaffected nodes.
This conservative certificate boundary preserves the existing Controller's
contract.

## Validation

The 23-test focused suite includes exact nonadditive boundary tokenization, mandatory
fit failure, dependencies/exclusions, permission revocation, inherited source
correction, unknown coverage, layout/demand caps, atomic configuration, independent
namespaces, current model/tokenizer binding, mutation during adapter encoding,
and administrative-snapshot disclosure controls.

An independent oracle exercises 100 live revisions over eight complete layouts.
It enumerates choices, interprets hard constraints and guards, counts the fixture
tokenizer's boundary merges independently, and recomputes the Pareto frontier
and selected weighted optimum without the Controller's evaluator or dominance
helpers. Selected revisions are additionally compared with cold evaluation.

The source/permission/metric records and encoder implementation remain explicit
premises. This gate establishes exact finite compilation under those premises;
it establishes no new LLM accuracy or provider execution result.
