# Recovered CPU MATH-500 primary cohort

The complete **500-problem Qwen3-1.7B-Base** cohort is retained here, including
the generated token paths, answers, trace confidences, model/data identities,
and replay observations. The declared split uses **250 even indices for
selection and 250 odd indices for held-out evaluation**. The numbers below
are for those 250 held-out problems, not for 500 independent test problems.

The amendment-15 certified override **loses to the strongest floor rule** on
this primary row: **55.6% versus 59.2%**, a difference of **−3.6 percentage
points**, with 3 versus 12 discordant successes and exact two-sided McNemar
**p = 0.03516**. This is a negative result, retained without changing the
predeclared selection procedure or benchmark population.

| Method | Correct / held-out 250 | Accuracy |
| --- | ---: | ---: |
| CoT greedy | 109 / 250 | 43.6% |
| PAL greedy | 80 / 250 | 32.0% |
| F0, CoT self-consistency at 8 samples | 124 / 250 | 49.6% |
| Certified override | 139 / 250 | 55.6% |
| Frozen decoder base, F4@16 | 144 / 250 | 57.6% |
| DEV-selected search at 16 samples | 143 / 250 | 57.2% |
| Strongest floor, F1@16 | 148 / 250 | 59.2% |

The override changes 21 decisions: 3 changes repair the frozen base and 8
break a correct base answer. The remaining changed decisions do not alter
correctness. Its difference from the frozen base is −2.0 points
(McNemar p = 0.22656). The DEV-selected 16-sample rule also trails the best
16-sample floor by 2.0 points (p = 0.26685, the contract's TIE classification).
F5@16 ties F1@16 at 59.2%; the scorer's declared tie order selects F1@16.

The frozen choices are `F4@16` for the decoder base,
`cot8+pal8:borda/tail/0.3/x2` for the 16-sample search, and
`mix8:borda/tail/1.0` for the 8-sample search. They were selected on the
even-index primary problems. A floor selected after seeing TEST is used
only as the explicitly declared comparison ceiling, not as a newly
deployable selection policy.

## Provenance and completion boundary

Generation is from [GitHub Actions run 47518672165](https://github.com/clpi/deterministic-llms/actions/runs/47518672165)
at source commit `512514165fcee95ab5fe32b54f457f173850cd13`, under
[`tasks/VALUE_AMEND_15.json`](../../../tasks/VALUE_AMEND_15.json).
The model is pinned to `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` and its
weight SHA-256 is
`6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`.
The MATH-500 data SHA-256 is
`35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`.
The raw records retain each producing runner's CPU and Python version.

All 50 primary artifacts were downloaded through the authenticated GitHub
artifact API. Every ZIP SHA-256 matched GitHub's reported artifact digest.
`manifest.json` retains the artifact IDs, ZIP digests, exact original JSONL
digests, and the indices in every shard. The compressed combined file keeps
the original JSON bytes of each row, sorted by index. The reproduction
script reconstructs and verifies all 50 original JSONL shard digests from
those bytes; no model or benchmark download is needed.

The recorded controls pass: **1,000 greedy paths**, **zero** with confidence
alignment below 0.99, and **300 / 300 identical greedy replay paths**.
These are the declared same-run controls. They do not establish general
cross-hardware determinism or mathematical correctness of the generated
solutions.

The final fresh scoring replay reports four symbolic-comparison timeouts from
`math-verify`. The existing scorer treats failed or timed-out comparisons
as nonmatches. Those messages remain in `REPRODUCE.log`; the original
answers remain in the raw capture for independent regrading. No theorem
of mathematical correctness is inferred from answer-cluster agreement.

**The full amendment-15 contract is incomplete here.** It also requires
100 Qwen3-4B-Base problems and the pooled comparisons. Those rows are not
included in this primary bundle. Partial secondary data is retained in
the sibling `math-secondary-cpu-partial/` directory and is not loaded by
the reproduction command. `CORRECTED.json` explicitly sets
`complete: false` and gates all primary contract claims to false. The
primary row's measured loss remains a valid observed result.

## Reproduce without model inference

From the repository root, using Python 3.12 in a virtual environment:

```sh
python -m pip install -r out/value/math-primary-cpu/requirements-scoring.txt
python harness/reproduce_math_snapshot.py --verify-only
python harness/reproduce_math_snapshot.py
# Optional: retain the freshly recomputed JSON elsewhere.
python harness/reproduce_math_snapshot.py --output /tmp/MATH_PRIMARY_RECOMPUTED.json
```

The preferred command uses `scorer-sources.tar.gz`: the exact twelve source
files named in the original manifest, retained from repository commit
`c10c937aad1b0a494524304d509436ddfca179a7`. Its 32,740 compressed bytes are
bound by `snapshot-receipt.json`, and every member must match the original
manifest's individual source SHA-256. The original manifest, raw capture,
summaries, and reproduction program are unchanged.

The launcher builds a temporary repository layout and starts a fresh
isolated Python process. It runs the original reproduction program with
the archived scoring sources and verifies the imported module locations.
Current harness changes, the caller's working directory, and `PYTHONPATH`
cannot substitute newer scoring code. No Git lookup, model, dataset, or
network request is required. Dependencies installed with `pip --target`
can be supplied explicitly using `--packages-dir /path/to/dependencies`.
The `--verify-only` command needs only Python's standard library.

The original program verifies exact scorer-source hashes before and after evaluation,
pinned scoring package versions, compressed and expanded data hashes, original shard hashes,
unique indices, model inputs, dataset identity, and the persisted summary
hashes. It reruns the corrected scorer and requires complete JSON equality
with `CORRECTED.json`, plus equality of every original field with
`HISTORICAL.json`. Default execution leaves the evidence bundle unchanged.
`harness/reproduce_math_primary.py` remains available as the original
command, with its strict checks against the current checkout. The snapshot
command preserves those checks inside the archived layout so future
development can proceed independently of historical reproduction.

`SNAPSHOT_REPRODUCE.log` records a fresh full-500 replay while all twelve
corresponding files in a separate current harness and its `PYTHONPATH`
were replaced with programs that immediately fail if imported. The replay
passed, verified all eleven imported scoring-module locations, and returned
exactly the retained corrected JSON and every historical field. It retained
the same four symbolic-comparison timeout diagnostics. Seven focused archive
controls also passed, including altered source bytes with a recomputed outer
archive hash, traversal paths, duplicated or missing members, archive
corruption, and substitution of the current reproduction program.

`HISTORICAL.json` was recomputed from the recovered rows using the original
scorer, not copied from a completed GitHub summary job. `CORRECTED.json`
uses the strengthened completeness and integrity checks. Fresh rescoring
uses Python 3.12 and the versions in `requirements-scoring.txt`; generation
used the CPU workflow's original environment, recorded in the raw rows.

## Checked reduction in repeated scoring work

The historical scorer requested correctness 137,000 times while evaluating
the same finite rule space. A control that memoizes each problem's immutable
answer-cluster result performed 2,606 unique correctness checks and returned
**exactly the same JSON** as the unmodified historical scorer on all 500
problems. The corrected scorer retains this per-problem cache. Every
historical result and frozen choice also matches the corrected summary.
The control took 89.65 seconds in this recovery environment; no paired
wall-time speedup or model-inference speedup is claimed from that single
timing. Raw results and comparison hashes are in `recovery-receipt.json`.
