# Retained search qualification

This bundle records the new residual-search runtime, its direct reuse of the
frozen Hugging Face development table, and the implementation/proof checks.
It contains complete certificates and work measurements, including the cases
where the search remains partial. No model was generated or paid job launched.

## Measured examples

| Example | Result | What the result establishes |
|---|---|---|
| Coupled 40-bit domain | 1,099,511,627,776 assignments; 40 splits; 1 evaluated candidate; remaining 1,099,511,627,775 covered; 6.202s search plus 0.765s cold audit | Exact candidate frontier for this declared polynomial, with a nonadditive product term; full enumeration was unnecessary. |
| Joint context and route | Initial cost 4; permission revoked 101; cost corrected 21; permission restored 4 | A coupled decision and its retained geometry respond correctly to changing admitted premises; independent exhaustive oracles agree. |
| Objective change | Cost-first selects cost 1 / quality 1; quality-first selects cost 3 / quality 3 with 0 evaluator calls | Query preferences reuse the previously evaluated candidates. This count does not assert zero hashing/copying/traversal time. |
| Opaque coupled evaluator | All 9 assignments evaluated; exact selection matches a separate finite oracle | General pure evaluators remain supported when no certified interval shortcut is available. |
| Frozen HF DEV domain | 114,415,582,592 assignments; all-strong incumbent re-evaluated; 58,672,571,158 candidates excluded; 55,743,011,433 unresolved | A source-bound feasible incumbent and remaining gap; this generic run is partial and establishes no new optimization or accuracy win. |

The 40-bit objective is a sum of nonnegative binary values plus one cross-factor
product. Its structure gives tight bounds. Its trillion-assignment domain is a
coverage demonstration, not evidence that every trillion-assignment problem is
easy. Arbitrary coupled evaluation remains exponential in the worst case.

## How the HF results were used

The adapter reads only the existing cascade `MANIFEST.json`, `DOMAIN.json`, and
`CONTRACT.json`. It verifies their bindings, all 250 even-index development
questions, seven public subjects, and 38 routes per subject. It opens no TEST
outcomes and changes no historical result.

The original development query minimizes generated tokens, then errors, then
abstentions, subject to errors≤24 and abstentions≤9. The verified nonnegative
integer counts permit the equivalent scalar objective:

\[
250\,\mathrm{tokens}+10\,\mathrm{errors}+\mathrm{abstentions}.
\]

The known all-strong route nominates an assignment through `admit()`. It submits
no claimed metric values; the runtime computes eligibility and score from its
current admitted DEV sources.

| Recorded quantity | Value |
|---|---:|
| DEV generated tokens / errors / abstentions | 321,237 / 24 / 9 |
| Nomination admission | 42 splits, 1 point; 3.939s |
| Additional search | 5 splits |
| Total retained geometry | 47 splits, 1 point |
| Total operation wall time | 35.178s |
| Separate certificate replay | 3.241s |
| Objective lower bound | 11,935,697 |
| Feasible incumbent upper bound | 80,309,499 |
| Certified remaining gap | 68,373,802 |
| Exact value / exact candidate selection / complete frontier | false / false / false |

The requested 35-second allowance is checked after nomination and between
complete steps. It is a soft allowance, not a preemptive deadline. Differences
in hardware or load can change the number of completed steps. The original
specialized additive solver retains its existing exact result; this broader
expression engine does not outperform it on this table. The experiment
demonstrates lawful evidence reuse, retained progress, and honest partial bounds.

## Implementation checks

All 67 current `harness/test_*.py` scripts were covered and passed. The initial
full gate discovered 65 scripts and exposed one integration failure: reachable
preparation changed a checkout after its observation had been journaled. The
fix admits the observation, query, and complete preparation delta together.
The regression preserves event replay equality and adds exact plan equality
after opening a fresh Journal instance.

Focused runs verify the fixed integration, the two newly discovered test
scripts, and the final revised residual tests. The combined log preserves the
original failure and its successful correction. `PYTHON-GATE.json` binds all 67
test contents and the relevant implementation sources.

The independent settlement oracle checks 80 raw finite models, including 52
feasible and 28 infeasible instances, against both contingent interpreters:
160 comparisons. It covers chance/adversarial branches, two resource
dimensions, negative rewards, min/max objectives, zero-probability outcomes,
and declared actual consumption.

Certificate controls reject a fabricated exact optimum assembled from
contradictory source values, contradictory support identities, false binding
to an included source receipt, omitted required absence observations,
hash-consistent false expression bounds, substituted computations, duplicate
children, unsupported claims, and stale durable heads.

## Lean qualification

The Lean 4.19.0 cold gate passed with 36 new public theorems and 179 axiom-census
results in total. `Prlm.Search.checked_frontier_exact` derives the exact
candidate Pareto frontier from an executable structural cut and local leaf
checks, including tied identities. The checker does not assume the desired
global coverage or optimum as an input premise.

The proof covers concrete signed-integer expressions and finite factor boxes.
The Python implementation additionally supports rational arithmetic, unknown
or ranged sources, richer predicates and option lookup. Python refinement,
external observation authenticity, and general world-model correctness are
not established by these theorems. See the [architecture and API](../../docs/live-incremental/RESIDUAL-SEARCH.md)
for the precise boundary.

## Files and reproduction

- `REPORT.json.gz`: full measured examples, source hashes, and certificates.
- `QUALIFICATION.json`: current source inventory and scope of checks.
- `PYTHON-GATE.json` and `PYTHON-GATE.log.gz`: final test inventory and preserved gate history.
- `LEAN-GATE.log.gz`: cold build, theorem census, and hygiene checks.
- `HISTORICAL-GATE.log.gz`: immutable original HF cut verification and scorer-identity checks.
- `MANIFEST.json`: file sizes and hashes for this qualification bundle.

Generate fresh measurements from this source revision:

```sh
python harness/residual_examples.py --output /tmp/residual-report.json \
  --hf-work 8 --hf-seconds 35
python harness/check_python.py
bash lean/check.sh
python harness/verify_historical_cut.py --audit --scoring
```

Verify every saved residual certificate and its implementation-source binding:

```sh
PYTHONPATH=harness python - <<'PY'
import gzip, hashlib, json
from pathlib import Path
from residual_search import SCHEMA, verify_certificate

root = Path.cwd()
bundle = root / 'out/residual-search'
manifest = json.loads((bundle / 'MANIFEST.json').read_text())
for name, item in manifest['files'].items():
    raw = (bundle / name).read_bytes()
    assert len(raw) == item['bytes']
    assert hashlib.sha256(raw).hexdigest() == item['sha256']
report = json.loads(gzip.decompress((bundle / 'REPORT.json.gz').read_bytes()))
for name, digest in report['source_sha256'].items():
    assert hashlib.sha256((root / 'harness' / name).read_bytes()).hexdigest() == digest
count = 0
def visit(value):
    global count
    if isinstance(value, dict):
        if value.get('schema') == SCHEMA:
            verify_certificate(value)
            count += 1
        else:
            for child in value.values():
                visit(child)
    elif isinstance(value, list):
        for child in value:
            visit(child)
visit(report)
print('verified residual certificates:', count)
PY
```

Recorded source observations remain premises. Arithmetic replay and coherent
receipt binding do not authenticate an external measurement. The source hashes
and reviewed Git revision identify the code under which these reports apply.
Later implementation changes require their own qualification.
