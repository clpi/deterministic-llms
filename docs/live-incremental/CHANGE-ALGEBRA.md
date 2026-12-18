# Change algebra inside the shared runtime

The existing runtime discovers dependencies and skips a callback when its
observations remain equal. This extension also repairs a callback's changed
result from its old result and changed inputs. Both paths use the same registry,
definitions, dependency graph, immutable receipts, forks and durable journal.
There is no separate relational database or policy cache.

Implementation: [incremental_runtime.py](../../harness/incremental_runtime.py)
and [incremental_relations.py](../../harness/incremental_relations.py).
Executable contracts: [test_incremental_relations.py](../../harness/test_incremental_relations.py).

## 1. The general derivative contract

For a computation `f`, an input state `x`, and an admitted input change `dx`, a
valid derivative must satisfy:

\[
f(x \mathbin{\oplus} dx)
= f(x) \mathbin{\oplus} Df(x,dx).
\]

This is a semantic obligation, not a requirement that every application encode
changes as subtraction. An append, a tombstone, a corrected observation, a
replaced implementation, or a structured tree edit can supply a different
lawful change action. A derivative can decline a particular change and use the
reference evaluator. Arbitrary programs continue to use ordinary tracked
evaluation; the ability to describe a program does not establish an efficient
derivative for it.

The implemented callback protocol returns the repaired **new value**. An
application can internally represent and apply its own output delta. The
runtime retains the old successful value and actual observations only for
operations that register a repair. It does not retain a second private world
state or make an old observation into an untracked current read.

```python
from incremental_runtime import Definition, Registry, Runtime, REBUILD

def total(reader, params):
    return sum(reader.get(params["source"]))

def repair_total(reader, params, previous):
    current = reader.get(params["source"])
    old = previous.get(params["source"])
    # A richer source format could carry an admitted sparse edit directly.
    return previous.value + sum(current) - sum(old)

registry = Registry().register("total", "1", total, repair=repair_total)
runtime = Runtime({"items": [2, 3]}, {
    "total": Definition("total", "1", {"source": "items"})}, registry)
assert runtime.demand("total").value == 5
runtime.update({"items": [2, 7]})
assert runtime.demand("total").value == 9
```

The arithmetic in this small API example still scans both lists. The relational
operators below demonstrate actual avoidance of unaffected row arithmetic.

### Repair API

| Interface | Contract |
|---|---|
| `register(op, version, evaluator, repair=fn, verify_repair=True)` | Pin the reference evaluator and optional derivative under one immutable operation/version. |
| `repair(reader, params, previous)` | Read every current dependency through the ordinary evaluation-scoped `Reader`; return the new JSON value or `REBUILD`. |
| `previous.value` | Defensive copy of the previous successful output. |
| `previous.get`, `exists`, `keys`, `scan` | Read only observations actually recorded by the previous successful evaluation; unobserved reads fail. |
| `previous.observations` | Immutable records with actual values, presence and observation mode, including evidence-mode reads. |
| `REBUILD` | Decline the derivative; run the reference evaluator and install its complete fresh trace. |
| `Reader.record_work(name, amount)` | Record declared operator work separately from evaluations, repairs, validation and copying costs. |

`verify_repair=True` executes the registered reference evaluator at the current
cut and compares both the exact canonical JSON result and complete ordered
dependency trace. A wrong value, missing new dependency, wrong observation mode,
or different support binding raises `RepairMismatch`; it never installs the
candidate repair. This trace comparison is deliberately stronger than just
comparing dependency sets. It preserves the runtime's exact cold receipt
identity contract.

This check is local to the repaired operation. Its computed children must
themselves satisfy their evaluator contracts. `Runtime.cold(node)` rebuilds the
whole demanded graph from empty computation caches for an end-to-end audit.

`verify_repair=False` is an explicit choice to trust a versioned derivative, just
as registering a reference evaluator trusts its versioned interpretation. The
runtime cannot prove an arbitrary Python derivative lawful. A negative control
in the test suite installs an intentionally wrong trusted derivative and shows
that the independent cold audit detects it. The performance example uses this
explicit trusted setting for the shipped algebra and then performs a cold audit.
Checked mode spends the reference-evaluation work and must not be advertised as
avoiding that work.

### Atomicity, lifetime and evidence

The old result remains dirty until a successful repair or rebuild is installed.
A failed repair cannot become a reusable answer. A caught failed tracked read
still invalidates the attempt, including attempts returning `REBUILD`. Successfully
computed children can remain cached, as with ordinary evaluation.

The repair reads the complete current trace, so changed branches can drop old
dependencies and establish new ones. A definition change skips the old derivative.
Multiple source edits before demand are compared against the last successful
evaluation, rather than an intermediate state that was never materialized.

Values and prior observations are defensive copies. Retained Readers stop working
after their evaluation. Forks copy valid repair observations; restoration through
the journal or `Runtime.restore` starts with cold computation caches. Registry
copies pin both reference and repair functions and their checking mode.

Ordinary value observers still avoid a repair for equal-value reassertions, while
the receipt's supporting evidence is renewed. Evidence observers can react to the
changed support. Repair statistics are operational data, not part of a semantic
value or an authorization decision.

## 2. One finite relation representation

A relation is a finite bag of JSON object rows:

```json
[
  {"row": {"team": "a", "cost": 3}, "weight": 2},
  {"row": {"team": "b", "cost": 5}, "weight": 1}
]
```

Each row occurs once in the encoding. Its positive integer weight represents
multiplicity. Duplicate row entries, zero weights, Boolean weights, negative
materialized weights and non-object rows are rejected. Canonical JSON gives
exact row identity: `true`, `1` and `1.0` remain distinct. `bag(rows)` constructs
the canonical representation from an ordinary list, combining duplicates.

Changes use the same representation with signed nonzero integer weights.
`difference(before, after)` produces a delta, and `apply_delta(before, delta)`
requires all final materialized counts to be nonnegative. Insertions and
retractions therefore participate in the same algebra. These counts are
multiplicities, not probabilities or confidence scores.

The representation can carry documents, claims, model candidates, grants,
inventory, compiler edges, experiment results or telemetry. The higher-level
schema determines what each row means. A join on an asserted grant is not proof
that the assertion is authentic. Anti-join proves absence inside its declared
finite right-hand relation; treating that as absence in the world additionally
requires the context layer's coverage contract.

## 3. Implemented operator family

`incremental_relations.install(registry)` installs these versioned operations.
It checks derivatives by default. Definitions are ordinary runtime `Definition`
values, built with `definition(operation, **parameters)`.

| Operator | Parameters | Maintained semantics |
|---|---|---|
| `project` | `source`, `fields` mapping output names to field paths | Push multiplicities through projection; coinciding rows add. |
| `map` | `source`, `fields` mapping output names to expressions | Transform only changed rows during repair. |
| `filter` | `source`, `predicate` | Apply the predicate to changed positive or negative contributions. |
| `union` | `sources` | Add all input bags, including repeated source occurrences. |
| `join` | `left`, `right`, `left_on`, `right_on` | Indexed equijoin with multiplicative counts and exact simultaneous-side repair. |
| `group` | `source`, `keys`, `sums` | Maintain per-group count and named exact integer sums. Empty groups disappear. |
| `distinct` | `source` | Maintain positive-support rows with weight one across count zero-crossings. |
| `anti` | Same keys as `join` | Retain each left row iff its right key has zero support. |
| `arrange` | `source`, `order` | Retain every row in a deterministic order; remove changed rows and binary-insert replacements. |
| `take` | `source` and one of `limit`, `limit_key` | Select the first `k` units of an ordered bag, validating the supplied ordering. |

Field paths are a name such as `"cost"` or a list such as `["left", "cost"]`.
Join outputs contain `{"left": left_row, "right": right_row}`, so field-name
collisions cannot silently overwrite data. Empty join-key lists denote a cross
join. Group outputs have `group`, `count`, and `sums` fields.

Expressions are inspectable JSON: `{"field": path}`, `{"literal": value}`, or
`{"op": operation, "args": [...]}`. Operations include exact integer
addition/subtraction/multiplication, exact JSON equality/inequality, integer
comparisons and Boolean conjunction/disjunction/negation. This small interpreter
does not execute source strings or introduce a hidden UDF registry. More general
pure computations remain available through the existing versioned registry.

Ordering uses ascending or descending integer/string fields, with canonical
row identity as the deterministic final tie breaker. Top-k counts multiplicities;
requesting two units from a row of weight three returns that row with weight two.

### The join cross-term is compulsory

Let `L' = L + dL` and `R' = R + dR`. Then:

\[
L' \Join R' - L \Join R
= dL \Join R + L \Join dR + dL \Join dR
= dL \Join R + L' \Join dR.
\]

The implementation uses the final form. Omitting the cross-term misses pairs
introduced by simultaneous insertions. Counting it twice overcounts those
pairs. Negative deltas must obey the same identity, including self-joins and
simultaneous withdrawal from both inputs. The tests exercise these cases with
independent expanded-row Cartesian products.

Projection, map, filter and union are linear on signed bags. Counts and integer
sums use addition/subtraction of changed contributions. Distinct and anti-join
are nonlinear at zero support; their derivatives explicitly inspect that
boundary. For anti-join, a right count changing from one to three does not remove
the left rows again. A count reaching zero can restore rows previously excluded.

### Top-k retains the excluded domain

`topk_definitions(name, source, order=..., limit=...)` lowers to two ordinary
definitions: an arrangement at `name + "/~arrangement"` and a selected view at
`name`. The arrangement retains every candidate. Revoking the current winner can
therefore promote a previously excluded candidate, without inventing it or
treating the old selected set as the complete domain.

`limit_key` makes the selection limit a tracked input. Changing that limit reuses
the existing arrangement. Changing a row repairs the arrangement by removing
the old row and binary-inserting the new row. This avoids sorting all unaffected
rows again, although the current Python list representation still incurs linear
copying, removal and insertion movement. `take` additionally checks the supplied
ordering; the associated comparisons are reported separately.

## 4. Compose an actual maintained context

```python
from incremental_runtime import Registry, Runtime
from incremental_relations import bag, definition, install, topk_definitions

definitions = {
    "permitted": definition("anti", left="documents", right="revocations",
                            left_on=["id"], right_on=["id"]),
    "totals": definition("group", source="permitted", keys={"team": "team"},
                         sums={"tokens": "tokens"}),
}
definitions.update(topk_definitions("selected", "permitted", limit_key="limit",
    order=[{"field": "priority", "direction": "desc"}]))

runtime = Runtime({
    "documents": bag([
        {"id": "a", "team": "x", "tokens": 20, "priority": 8},
        {"id": "b", "team": "x", "tokens": 10, "priority": 4}]),
    "revocations": [], "limit": 1,
}, definitions, install(Registry()), scope="context-example")

assert runtime.demand("selected").value[0]["row"]["id"] == "a"
runtime.update({"revocations": bag([{"id": "a"}])})
assert runtime.demand("selected").value[0]["row"]["id"] == "b"
assert runtime.demand("selected").to_record() == runtime.cold("selected").to_record()
```

These derived values can feed the existing finite candidate controller, the
contingent policy interpreter, a context subscription, or a release predicate.
The journal can persist their inputs and definitions through its existing event
protocol. No special relation-specific persistence path is required.

## 5. Executed work evidence and verification

Run:

```sh
python harness/test_incremental_relations.py -v
python harness/incremental_relations.py
```

The executable work example joins 32 left rows with 24 matching right rows,
maintains a grouped summary and selects three ranked left rows. Inserting one
new left row yields the following counts:

| Work | Incremental | Cold |
|---|---:|---:|
| Join pair contributions | 24 | 792 |
| Group row contributions | 24 | 792 |
| Sort/insertion comparisons | 6 | 113 |
| Ordering-validation comparisons | 32 | 32 |
| Right rows indexed | 24 | 24 |

The complete current receipts for both demanded results equal their cold
rebuild receipts. The incremental run executes three derivative callbacks and
one ordinary selection callback; the cold run executes four reference callbacks.
These are measured operator-work counts for this supplied finite example. They
are not elapsed-time speedups, model-inference results, or an end-to-end
complexity bound.

Parsing full input bags, computing their differences, copying JSON values,
rebuilding indexes, moving arrangement entries, hashing snapshots and serializing
receipts still incur work proportional to larger materializations. The next
representation optimization can replace these encodings with validated sparse
change handles and persistent arrangements without changing the semantic law.
That optimization is not claimed here.

The new suite checks the generic repair protocol and the operator family. Its
400 generated multi-source histories compare six demanded views against
independently written expanded-row oracles and fresh cold receipts. Additional
cases cover simultaneous join changes, multiplicity, hidden new dependencies,
empty inputs, invalid expression schemas, failed repairs, caught read failures,
forks, cold restoration, dynamic fallback, evidence renewal, source corrections,
top-k revocation, and invalid supplied ordering.

These tests and the algebra above establish the implemented finite reference's
tested scope. They are not a formal refinement proof of Python, an automatic
proof for arbitrary registered derivatives, or permission to drop source
coverage and authority premises.
