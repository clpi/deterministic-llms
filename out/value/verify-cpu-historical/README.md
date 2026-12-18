# Historical CPU verification summary

This directory preserves the original amendment-16 CI summary from
[GitHub Actions run 47520196231](https://github.com/clpi/deterministic-llms/actions/runs/47520196231),
generation/scoring source `850e34702ac6ef8d41abb3b7302f0018da599a1c`.
The completed workflow produced artifact **15962225076**, named
`verify-summary`. Its ZIP SHA-256 matched GitHub's reported artifact digest:

`a35d9f7f5bcb6a5a41c52eab6b24b3501df5433584b079c59f1648e52207a96d`

`verify-summary.zip` is that downloaded archive. `VERIFY.json` is its exact
summary payload. `metadata.json` records the source, artifact identity,
verified archive digest, extracted-summary digest, and qualification scope.

## What the source reports

Each model has 400 GSM8K problems. The problem-only-checker decoder D16
underperforms the source's strongest floor on both model rows:

| Model | D16 accuracy | Strongest floor | Difference | Source verdict |
| --- | ---: | ---: | ---: | --- |
| Qwen3-0.6B-Base | 59.0% | 69.25% | −10.25 percentage points | LOSS |
| Qwen3-1.7B-Base | 70.25% | 79.25% | −9.0 percentage points | LOSS |

The source records 6,400 checker programs. Across the two model rows its
override accounting contains 15 repairs and 87 regressions. F7
self-verification is 2.0 points below plain self-consistency on each row.
These are preserved historical measurements, not a new successful decoder
or evidence of improvement.

## Qualification boundary

**This is summary-only historical evidence.** The raw verification rows
are not included here and have not been independently rescored in this
recovery. Authenticating the downloaded artifact establishes which bytes
were retrieved; it does not independently verify the source computation.

The summary explicitly sets `math_included: false`. It does not complete
MATH-500 verification, the secondary MATH cohort, the process-reward/stack
experiment, or any GPU evaluation. Its pooled fields remain intact as
historical source output; no pooled generalization claim is made here.
Some source p-values are rounded to `0.0`; that is the source's output
precision, not a literal probability of zero.

The previously inspected run 47521894376 had a skipped summary while this
source run was still pending. This directory instead contains the actual
summary produced when run 47520196231 completed.
