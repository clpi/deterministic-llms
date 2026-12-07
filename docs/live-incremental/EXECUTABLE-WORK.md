# Persistent executable answers

PRLM can now keep a task as an executable answer. A provider proposes a small
parametric program once; the existing dependency runtime executes that program
against current sources, and an independent task checker must accept each
answer. New source values can produce new answers without asking the provider
to regenerate the procedure.

This is a product entry point over the existing Runtime, Journal, inference
Bridge and resource Actuator. It does not introduce a second cache, a second
event store, or an alternative expression language.

## The product decision

The earlier MATH routing experiment selected the strong model directly. Its
result does not justify a claim that a cheaper routing rule has surpassed that
model. The next useful capability is to stop repeatedly asking a model to carry
out a procedure whose admitted meaning can already be executed.

For example, a procurement task maintains subtotal, total, budget headroom and
approval as quantity, prices, tax and budget change. A scheduling task maintains
start, finish, slack and deadline admission as durations and release times
change. A compiled answer handles new numeric values, including values never
present in a prior request. A cached prior answer alone cannot do that.

The user-visible artifact consists of the task contract, admitted program,
current checked outputs and their evidence. Its lifetime can span requests and
process restarts. A contract change requires a new admission; a data change
reuses the program only if the current checker accepts the resulting answer.

## One durable path

`harness/executable_work.py` supplies `Work`. `harness/executable_program.py`
adapts the existing exact-rational expression interpreter to tracked logical
inputs and a caller-supplied checker. Provider proposals use the existing
`selective_policy.Observation`; reservations, claims, actual charges and
retained observations use the existing inference Bridge.

The contract has exactly these fields:

```python
contract = {
    "intent": "subtotal = quantity * price; total = (subtotal + shipping) * "
              "(1 + tax_rate) + 3; headroom = budget - total; "
              "approved = 1 if total <= budget, otherwise 0. "
              "Use exact arithmetic and a parametric program over the inputs.",
    "inputs": {
        "quantity": "procurement/quantity",
        "price": "procurement/price",
        "shipping": "procurement/shipping",
        "tax_rate": "procurement/tax_rate",
        "budget": "procurement/budget",
    },
    "outputs": ["subtotal", "total", "headroom", "approved"],
    "checker": {
        "op": "example.procurement-checker", "version": "1",
        "params": {"handling_fee": 3},
    },
    "guards": ["permission/procurement"],
}
```

The provider receives the public task intent, named current input values,
requested output names and expression grammar. Private checker bindings,
checker parameters and permission facts are excluded from that projection.
The public intent must therefore state the full desired behavior, including
fixed constants; the bundled templates specify every formula explicitly.
The provider returns JSON containing `metrics` and `constraints`.
Expressions read logical names such as `quantity`,
never arbitrary facts from the Journal. The contract maps those names to the
actual sources. Integer and rational values are exact: a rational is encoded
as `[numerator, positive_denominator]`.

The checker is registered by the application, separately from the provider:

```python
registry = install(Registry())
register_checker(registry, "example.procurement-checker", "1", check_procurement)
work = Work(journal, "live")
work.bridge.actuator.configure("proposal-budget", {"fixture_proposal_units": 30})
work.configure("declare-procurement", "procurement", contract)

first = work.answer("procurement", provider=provider)
# Source changes are ordinary Journal commits with expected_head.
updated = work.current("procurement")
work.publish("publish-procurement", "procurement")
```

The checker callback receives `(reader, inputs_mapping, metrics, parameters)`.
It returns `{"accepted": bool, "reason": str}`. Any source or policy fact it
uses must be read through the tracked `reader`. The examples use independent
imperative `Fraction` calculations; they do not call the proposed expression
program to compute the reference answer.

`Work.current(task)` returns a Runtime receipt. A `ready` receipt contains its
checked `answer`; `needs_model` means a program must be proposed or replaced;
`blocked` means current authority forbids use; `unknown` means required current
information is unavailable. `Work.answer` may request a bounded number of
proposals when the task needs one. It does not turn missing inputs or missing
permission into permission to spend. Only current ready receipts can be
published.

## Command-line workbook and model adapter

The CLI preserves a workbook in a supplied SQLite file. Each command can run
in a separate process:

```sh
python harness/executable_work_cli.py --db /tmp/work.sqlite init --template procurement
python harness/executable_work_cli.py --db /tmp/work.sqlite answer --fixture
python harness/executable_work_cli.py --db /tmp/work.sqlite update --values '{"quantity": 250}'
python harness/executable_work_cli.py --db /tmp/work.sqlite show
python harness/executable_work_cli.py --db /tmp/work.sqlite publish
python harness/executable_work_cli.py --db /tmp/work.sqlite permission --deny
python harness/executable_work_cli.py --db /tmp/work.sqlite audit
```

`--fixture` explicitly selects the authored demonstration program. `update`
executes and checks the retained program against the new values. `show` returns
the current status, answer, resource totals and whether provider work needs
reconciliation. `remove` retracts a named input; `permission --allow` restores
the local permission fact. These commands neither authenticate an outside
authority nor publish to a remote service.

`init --token-budget 0` intentionally grants no neural generation budget. The
fixture path has a separate resource budget and remains usable, as do updates
to an admitted executable. A positive proposal bound must fit the available
generated-token capacity before the Actuator will admit model dispatch.

`harness/executable_work_provider.py` exposes
`LMProvider(lm, max_new=..., context_window=...)` for the existing model adapter.
On a machine with the adapter's model dependencies and supported GPU, a new
workbook can request a program from a Hugging Face model:

```sh
python harness/executable_work_cli.py --db /tmp/model-work.sqlite init --template procurement
python harness/executable_work_cli.py --db /tmp/model-work.sqlite answer --model MODEL_REPOSITORY --max-new 1024
```

Replace `MODEL_REPOSITORY` with the selected model. `answer` loads the model only
when the task needs a proposal. A ready retained program does not require
loading model weights again. Generated-token admission uses the declared
maximum and records the actual returned observation through the same Bridge.
The adapter's availability does not turn the fixture benchmark below into a
model-backed experiment; model proposal success, output quality and inference
timings require their own actual execution receipts.

Provider adapters expose `identity`, positive integer `max_cost`, `cost_unit`
and `propose(request)`. Actual consumed cost remains attached to the observation
even when the program fails to justify an answer. Ambiguous completion retains
its resource liability and requires reconciliation; silently repeating an
uncertain call would not be safe accounting.

## What acceptance means

An accepted answer establishes agreement with the registered checker **at the
current source cut**. It is not a proof that the proposal is correct for every
future input, nor a proof that the checker captures arbitrary natural-language
intent. The caller owns the checker and must version changes to its meaning.

Future inputs are checked again. A proposal that happens to pass one snapshot
but fails another cannot retain `ready` status on the second snapshot. The
runtime tracks program, contract, sources, guards and checker dependencies so
that unchanged outputs and renewed supporting evidence remain distinguishable.

Source removal produces an unresolved answer when the source is needed.
Source restoration can reuse the admitted program. Revocation blocks use even
if the output bytes are cached. Changing the contract creates a new proposal
identity rather than relabeling historical evidence. Restart re-registers the
same operation versions and restores the Journal state.

The expression interpreter admits bounded JSON expression programs. It does not
execute arbitrary Python emitted by a model. This landing does not synthesize
the independent checker, authenticate external data, establish remote exactly
once effects, or turn arbitrary prose generation into a verified algorithm.

## Executable examples and comparators

Run:

```sh
python harness/executable_work_examples.py
python harness/test_executable_work_examples.py -v
```

The default run uses two task domains and 128 distinct updates per domain.
Each update is checked against both an independent imperative reference and a
cold evaluation of the same Runtime. Lifecycle controls cover data removal and
restoration, permission revocation and restoration, unrelated edits, changed
contracts, restart, publication, and updates that change every input.

Three paths are measured:

| Path | What it does | Interpretation |
| --- | --- | --- |
| PRLM executable work | Calls a fixture provider to obtain a parametric program, admits it durably, then executes and checks new answers | Measures the actual integration and fixture call elimination |
| Full-request exact cache | Calls a deterministic answer fixture once per distinct complete request and retains exact repeats | A transparent exact-response-cache control, not a reproduction of DSPy or LangGraph |
| Program supplied from the start | Executes the independent imperative procedure directly | Conventional deterministic baseline; needs no model and is expected to be faster locally |

The provider is a deterministic fixture that returns an explicitly authored
program. Its cost unit is `fixture_proposal_units`, not tokens or dollars. The
request-cache provider is likewise a fixture. Callback counts are actual calls
to these fixtures. They demonstrate which requests the integration avoids;
they do not measure neural inference speed, token savings, model quality, or a
provider invoice.

The JSON report separates initial construction and proposal admission from
update work, includes lifecycle re-admission charges, and reports local timings
for each comparator. Main-workload and complete-lifecycle callback ratios are
separate: the latter includes the changed contract and global-edit controls.
For 128 updates per domain the expected main counts are 258 exact-cache calls
and two program proposals; the complete lifecycle also needs three new
exact-cache answers and one new program proposal. The ratios are therefore
129 and 87 respectively, both describing these fixture callbacks only.
PRLM timing includes source commits, Journal operations,
program execution, current checking and explicit cold/reference audits. These
CPU timings must not be multiplied by fixture callback ratios to invent an
LLM latency improvement. The all-input-change control tests correctness and
zero additional proposals; it does not establish selective-repair savings.

The prewritten program control is essential: this product is a way to turn
interpretable work into executable work, not evidence that a language-model
system outperforms a correct existing algorithm at that algorithm's own task.
Provider-backed longitudinal experiments must include initial synthesis,
verification, fallback, storage and maintenance costs before making an
end-to-end efficiency claim.

## Relationship to prior work

The components have substantial prior art. [DSPy](https://dspy.ai/3.2.1/tutorials/cache/)
provides persistent response caches, and [LangGraph](https://langchain-ai.github.io/langgraph/concepts/persistence/)
provides durable graph state and replay.
[REVISE](https://arxiv.org/abs/2609.00643) studies dependency-guided recovery of
affected workflow regions under online revisions.
[ReaComp](https://arxiv.org/abs/2605.05485) compiles reasoning into reusable
symbolic solvers, and [SkillCompiler](https://arxiv.org/abs/2610.39508) compiles
well-specified skill operations into reusable programs.

PRLM's immediate contribution here is the integrated repository contract:
parametric execution, current independent checking, source and authority
revalidation, durable provider evidence and resource accounting through one
existing runtime. Priority, universal applicability and superiority over those
systems are not established by this landing.

The dependency-completeness failure described in
[When Facts Change, Which Decisions Break?](https://arxiv.org/abs/2611.19859)
also applies to model-authored support lists: an initial read trace can omit an
alternative that becomes relevant later. This implementation uses executable
tracked reads and a separately supplied checker instead of trusting a model's
assertion that its dependency list is complete. The checker still needs to
cover the task's intended current behavior.

The machine-readable acceptance scope is
[`tasks/EXECUTABLE_WORK_CONTRACT.json`](../../tasks/EXECUTABLE_WORK_CONTRACT.json).
