# Fresh Idol-facilitated PRLM experiment

`IDOL_HF_E2E_CONTRACT.json` freezes the models, dataset revisions and bytes,
question populations, decoding rules, generation limits, audit subset and
development/evaluation split before the fresh Hugging Face execution.

## Executed path

The actual Hugging Face tokenizer is registered with the existing context
compiler. A Journal policy certificate authorizes the compiled prompt and
decoder invocation. The existing inference bridge and actuator reserve and
claim the physical output-token allowance before model execution. Each PRLM
step sends the full quantized model logit vector and prefix-derived axes into
the Wasm program compiled from `native/idol/select.id` by the native Idol
compiler. Its exact winner, runner-up and margin are checked against a separate
full-vocabulary integer implementation. Returned observations must match their
durably admitted prompt and decoder before becoming reusable evidence.

The compiled Idol code selects the next token. It does not claim to optimize
an entire autoregressive sequence. Quantized zero-axis selection is reported
separately from ordinary floating-point greedy decoding.

## Paired population

Both pinned Qwen3 Base models run greedy, seeded sampling, zero-axis PRLM and
fixed-axis PRLM. The 32 GSM8K development questions select one configuration
using errors, then output tokens, then canonical option identity. That policy
is frozen through the existing policy controller before any of the 96 GSM8K
evaluation questions run. Another 32 MATH questions provide a separately
reported, previously used question population with freshly generated outputs.
All eight configurations run on every question; invalid answers remain in the
denominator. This yields 1,280 primary model paths plus explicit integration
controls. The paid smoke is a different, small population and is not reported
as evaluation accuracy.

## Integration controls

Real model observations are reused after unrelated edits and restart. Revoked
authority and stale policy block dispatch. Recertification restores eligibility
without another model call. Reweighting a retained full logit vector checks the
conditional next-token result with no neural computation. A meaningful source
edit regenerates its context and is compared with a cold generation. A
deliberately injected settlement-storage failure retains the consumed work and
is recovered without regenerating the model output. These are controlled
experiments; the injected storage failure is not a claim of a real provider
outage. Physical charges, held liabilities and Journal integrity are checked.

## Evidence and execution

`harness/hf_idol_run.py` fetches an immutable source commit, checks the contract
and native artifact, qualifies the GPU driver, pins added dependencies and
runs `harness/idol_prlm_experiment.py` with bounded runtime. It does not create
provider jobs. The paid submission uses the connected Hugging Face Pro account
and an explicit budget reservation. Source, runtime, model/data hashes, raw
outputs, traces, the selected policy, SQLite journals and partial-failure
receipts are preserved by incremental, content-addressed log transport.

`harness/idol_prlm_verify.py` independently reconstructs the declared experiment
inventory and replays the predeclared raw-vector audit subset. Other steps have
online comparison and trace hashes, not independently retained raw logits.
Accuracy and paired comparisons are computed after inference. No accuracy
benefit, universal hardware determinism, sequence optimum or source-to-binary
compiler proof is presumed by this contract. Completion requires the actual
provider execution, intact recovered evidence and successful independent
verification; local tests alone do not establish completion.
