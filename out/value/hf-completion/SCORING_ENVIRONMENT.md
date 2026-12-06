# Exact parent and generated-checker environments

The retained evaluation has **two Python dependency contexts**. Both used
Python 3.12.16 on Linux x86-64, but the parent receives explicit `PYTHONPATH`
dependencies while generated-checker workers run the same interpreter with
`-I` and an empty environment. Those workers deliberately ignore `PYTHONPATH`.

| Dependency | Parent scorer | Isolated generated-checker worker |
|---|---:|---:|
| NumPy | 2.5.3 | 2.3.5 |
| SymPy | 1.14.0 | 1.14.0 |
| SciPy | Not required by the scorer | 1.17.0 |
| Matplotlib | Not required by the scorer | 3.10.8 |
| mpmath | 1.3.0 | 1.3.0 |
| math-verify | 0.8.0 | Not installed; not required by the checker launcher |
| latex2sympy2_extended | 1.10.2 | Not required by the checker launcher |
| antlr4-python3-runtime | 4.13.2 | Not required by the checker launcher |

An import census of syntactically valid retained checker programs found SymPy,
SciPy, NumPy and Matplotlib as their explicit nonstandard imports. The worker
versions above were observed using the same `python -I` and empty-environment
launch as the scoring code. `SCORING_RUNTIME.json` retains the observations.
Unrelated installed packages are not inferred to be execution dependencies.

Installing only the parent's NumPy version into the main environment would
change the generated-checker environment. Full replay checks both contexts
before executing any scorers and rejects a mismatch. Standard-library
`--verify-only` checks do not require any particular numerical packages or
Python minor version; that is the mode run by CI.

## Recreate the recorded split

Use a Python 3.12 environment for the original interpreter family. Install
the worker dependencies into that environment and install the parent
dependencies into a separate target directory:

```sh
python3.12 -m venv .venv-prlm-scoring
.venv-prlm-scoring/bin/python -m pip install numpy==2.3.5 scipy==1.17.0 sympy==1.14.0 matplotlib==3.10.8 mpmath==1.3.0
.venv-prlm-scoring/bin/python -m pip install --target .prlm-parent-deps numpy==2.5.3 math-verify==0.8.0 sympy==1.14.0 mpmath==1.3.0 latex2sympy2_extended==1.10.2 antlr4-python3-runtime==4.13.2
```

Then launch the parent with `PYTHONPATH` set to the **absolute** path of
`.prlm-parent-deps`. For example, from a checkout at `/work/prlm`:

```sh
PYTHONPATH=/work/prlm/.prlm-parent-deps .venv-prlm-scoring/bin/python out/value/hf-completion/reproduce_scoring.py --check-runtime
PYTHONPATH=/work/prlm/.prlm-parent-deps .venv-prlm-scoring/bin/python out/value/hf-completion/reproduce_scoring.py
```

The worker's `-I` retains the virtual environment's libraries while discarding
the parent's target directory. No model weights, provider credentials or paid
inference are needed. The two per-cohort GSM snapshot reproducers also accept
`--check-runtime` and use this dependency split.

## What exact reproduction checks

The full pipeline compares all saved JSON values, including fitted floating
point parameters and per-question predictions. This is a check, not a promise
that all platforms will produce identical results. Different Python builds,
numerical libraries, processor architectures, scheduling or resource pressure
can change a bounded worker's timeout outcome. The pipeline reports a mismatch
instead of rounding away numerical differences or calling changed outputs the
same experiment.

Stored generated programs execute only in the existing bounded subprocess
protocol: up to five CPU seconds for a candidate and an outer wall limit of
`10 + 6*n` seconds for a batch of `n` extra candidates. The full stack and
holdout analyses can therefore take substantially longer than the checksum
verification. Their original semantics, limits and negative results are
preserved in the archived scorer source.
