# Initial Hugging Face attempt: historical receipts

**Historical snapshot.** This document describes the first attempt before the
credit reconciliation and successful continuation. For current completion,
results, budget and original-output recovery, see
[the completed campaign](../hf-completion/README.md). The statements below
about missing archives and unresolved billing describe that earlier snapshot.

**The smoke run completed; the four full production jobs were canceled before
a usable production archive was received. Full GPU evaluation is incomplete.**
The provider reported `CANCELED` with no explanatory message. No cancellation
was requested by this implementation session. The retained provider responses
do not identify the actor or cause.

## Account and spending scope

The user authorized account `clpi` and a total spending limit of USD 30.
`BUDGET.json` retains USD 21.89 in conservative timeout reservations, including
startup allowances and the smoke. **Reservations are not actual charges.** No
invoice charge or account balance was available through the installed connector,
so `actual_usd` remains null. No credit purchase or automatic recharge was made.

Hugging Face's current documentation says PRO includes USD 2 monthly credits
usable on Jobs, and paid compute stops when the credit balance reaches zero.
The cancellation timing is compatible with exhaustion of that allowance. This
is a hypothesis, not a verified balance or cancellation diagnosis. The connector
has Jobs access but lacks the `read-billing` scope; the billing page requires
account sign-in. Further paid submission must first resolve that access and any
possible intentional cancellation.

Official references: [billing FAQ](https://huggingface.co/docs/hub/billing),
[included credits](https://huggingface.co/docs/inference-providers/pricing),
[Jobs pricing](https://huggingface.co/docs/hub/en/jobs-pricing), and
[billing API permissions](https://github.com/huggingface/huggingface_hub/issues/5365).

## Jobs

| Cohort | Job | Provider timeout | Reserved ceiling | Last logged complete base checkpoint |
|---|---|---:|---:|---:|
| Smoke, all four cohorts × 2 examples | `6b14ad17dccc34da9455f6f2` | 20 min | USD 1.05 | Completed all phases |
| MATH, Qwen3-1.7B, 500 examples | `6b14b0b1dccc34da94560650` | 180 min | USD 7.71 | 32/500 |
| GSM8K, Qwen3-1.7B, 400 examples | `6b14b0bddccc34da94560673` | 120 min | USD 5.21 | 64/400 |
| GSM8K, Qwen3-0.6B, 400 examples | `6b14b0c2dccc34da9456068f` | 90 min | USD 3.96 | 128/400 |
| MATH, Qwen3-4B, 100 examples | `6b14b0c6dccc34da94560698` | 90 min | USD 3.96 | 64/100 |

Checkpoint counts in the canceled jobs are progress messages, not recovered
row artifacts and not scorable results. The last output contains no final
artifact frame. The initial implementation stored checkpoints on the Job's
ephemeral filesystem and exported them at normal/handled exit. Abrupt provider
termination did not execute that export path. A successful smoke cannot prove
durability across hard termination.

Production source was pinned to
`4a2ac39143945ca4a4dcf874ae0d013a07d0af6d`. All four jobs used A100 80GB hardware,
batch size 64, fixed 32-problem checkpoints, float32 for the smaller models and
bfloat16 for 4B. `CAMPAIGN_PLAN.json` records the complete declaration.
`PROVIDER_FINAL.json` contains the observed completed-smoke/canceled-production
provider snapshot.

## Retained smoke

`smoke-receipt.json.gz` is the compressed provider-log response containing the
complete exported artifact. Decoding verifies its archive digest, every file,
sizes, chunk order, paths and complete membership before extraction:

```sh
gzip -dc out/value/hf/smoke-receipt.json.gz > /tmp/prlm-smoke-receipt.json
python harness/hf_receipts.py decode /tmp/prlm-smoke-receipt.json /tmp/prlm-smoke
```

Use a new destination directory. The captured artifact contains 33 files,
738,252 uncompressed bytes and 126,073 compressed bytes, with archive SHA256
`432b48fb7dd97f3833993eafeed8e2716c08362063921e150c4d41dcd2509d75`.
The model body exited 0 after 527.215 seconds. Every one of the eight smoke rows
reported identical greedy replay, both in the original mixed batch and alone.

The smoke used source `b984e379960645d3944d995753cde90cf310301f` and predates
production's reward input-token/source metadata. Its recorded 16 phase checks
passed under that validation revision. It is deliberately not accepted as a
complete campaign under the stronger current provenance requirements.

## Improvements prepared for continuation

- Exact source, dataset, model, dtype, batch and checkpoint identities.
- Deterministic memory-aware batching and replay of the original mixed batch.
- Atomic base, checker, extra-sample and reward checkpoints.
- Finite numeric evidence, complete reward metadata and source-row binding.
- Strict complete-population checks, separate from scientific control outcomes.
- Verified log transport that handles provider line wrapping and retains a
  bounded compressed artifact. The final log-frame cap is 16 MiB; it is a
  transport bound, not a promise that arbitrary experiments fit.
- Checkpoint hydration from validated aggregate rows and original checkpoint
  identities, so completed work can be resumed when its artifact is retained.

The current wrapper additionally supports explicitly mounted output storage
and cooperative termination handling. For long continuation runs, provide a
durable output volume and require the output path to be mounted before model
work begins. HF documents that volume mounts are authorized on Job creation
and do not require a repository-write token inside the model process. Verify
that outputs actually arrive in the durable destination. Mounted-path detection
and signal handlers do not guarantee persistence through every provider failure
or hard kill. See [Jobs persistence guidance](https://huggingface.co/docs/hub/en/jobs-manage#persist-your-results).

## Validate a completed four-cohort run

`harness/hf_campaign.py` validates the exact original 4a2 campaign. Its input is
four recovered directories, saved provider inspections, and the exact public
dataset files. It checks provider completion separately from receipt completion,
reconstructs checkpoint input/row digests, verifies all phases and rejects
conflicting IDs, mixed CPU/GPU provenance, missing reward identities and nonfinite
scores. Import repeats trusted validation and installs a new scoring directory
atomically.

```sh
python harness/hf_campaign.py COHORT1 COHORT2 COHORT3 COHORT4 \
  --provider-jobs inspections.json \
  --math-data math-test.jsonl --gsm-data gsm8k-test.parquet \
  --output CAMPAIGN.json --import-dir NEW_SCORING_DIRECTORY
```

The validator requires the pinned source Git object locally. A continuation
with changed source must declare that identity and update the explicit campaign
contract; it cannot silently mix generations with the previous attempt.

For an interrupted run with an actually retained aggregate artifact:

```sh
python harness/hf_campaign.py INTERRUPTED_DIRECTORY \
  --hydrate-dir NEW_RESUME_DIRECTORY \
  --math-data math-test.jsonl --gsm-data gsm8k-test.parquet \
  --output HYDRATION.json
```

Hydration does not reconstruct missing generations from progress messages.
After complete verified import, run the MATH, verification and stack scorers,
then the frozen holdout evaluator. Preserve each model/domain's result,
control failures and measured cost categories. Do not substitute CPU rows for
missing GPU rows or call token accounting a measurement of total compute.
