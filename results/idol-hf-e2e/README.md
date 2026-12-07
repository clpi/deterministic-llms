# Native Idol and Hugging Face PRLM validation

This experiment executes actual model inference through the existing context
compiler, Journal, policy controller and physical resource ledger. The PRLM
decoder calls the Wasm selector compiled from `native/idol/select.id` at every
next-token decision. The selected token is fed into the next neural forward
pass. Each resulting observation must match its durably admitted prompt,
model, decoder, batch and implementation identities before it becomes reusable.

## Execution status

The complete smoke has passed. The main experiment is running; its results
will replace this status before this evidence change is landed.

| Attempt | Provider job | Source | Recorded outcome |
|---|---|---|---|
| Smoke 1 | [6b1680245f905d9800644123](https://huggingface.co/jobs/clpi/6b1680245f905d9800644123) | `1e35124699d714aa606b64b6fa3f0ed1a46ffa81` | Canceled during bootstrap after the local gate exposed an incorrect source-edit status assertion. Partial transport retained. |
| Smoke 2 | [6b168103dccc34da945cd0e9](https://huggingface.co/jobs/clpi/6b168103dccc34da945cd0e9) | `4da0b74afc65a686320bcc5afd19dbd4ed645e83` | Both pinned models loaded; the strict JSON boundary rejected PyTorch's version subclass before the first generation. Complete failure evidence retained. |
| Smoke 3 | [6b1681e35f905d98006442b2](https://huggingface.co/jobs/clpi/6b1681e35f905d98006442b2) | `01316facc448341f18f22365a2775c7a33c35d8f` | Completed; independent model-input, native, Journal, dataset and Lean checks passed. |
| Main | [6b1684a4dccc34da945cd4a6](https://huggingface.co/jobs/clpi/6b1684a4dccc34da945cd4a6) | `ce404c337a6c1f91225ac2da9e8046ef19a68473` | Running the frozen 1,280-path population. |

The exact pre-execution contract is
[`IDOL_HF_E2E_CONTRACT.json`](../../tasks/IDOL_HF_E2E_CONTRACT.json), SHA-256
`71523a1c73f5d08368b5294b46491f2c132f15be47eac8b19edbd1fd4df551a5`.
It remains unchanged across all four attempts. Failed and canceled attempts
are not scientific observations and remain in the spending record.

Later operational hardening in this PR lets a successfully completed main
worker use unused body-budget time for its final evidence export. The absolute
launcher budget remains `seconds + 315`; failed or interrupted main runs keep
their 300-second export cap, and smoke keeps 45 seconds. Extended successful
exports remain interruptible. All 23 launcher tests pass, including an actual
encoder/reconstruction test whose simulated pacing takes 330 seconds and a
real SIGTERM interruption test. This change applies to future launches. The
main experiment recorded above continues to identify its original `ce404c3`
producer and original 300-second final exporter.

## Frozen comparisons

Both pinned Qwen3 Base models, 0.6B and 1.7B, run all four methods on every
question: floating-point greedy, seeded temperature-0.7 sampling, compiled
Idol selection with zero weights, and compiled Idol selection with fixed
repetition/no-loop weights. Logits are rounded to exact integers at scale 256.
Zero weights therefore mean quantized greedy; it is a separate comparison
from the floating-point baseline.

The main population contains 32 GSM8K development questions, 96 GSM8K evaluation
questions and 32 MATH questions. The GSM8K indices exclude the first 800
questions in the earlier campaign's fixed permutation. This is an experimental
holdout, without a claim about the models' pretraining data. MATH questions were
used before; this experiment generates fresh outputs on those same questions.

The development set chooses one model/decoder configuration by errors, output
tokens and canonical option identity. The existing policy controller freezes
that exact finite decision before the first evaluation claim. The selected
configuration runs first on evaluation questions. All other configurations
are additional paired research work. Their collection cost is retained and
is not presented as the selected configuration's deployment cost.

Every failed or invalid answer remains in its original denominator. MATH
answers are compared individually with their gold using pinned math-verify
0.8.0 and SymPy 1.14.0. The analysis retains paired discordant counts and
uncertainty; it does not pool model results into a spurious larger sample.

## Completed smoke evidence

The successful smoke completed all 16 primary paths, emitting 384 tokens and
executing 192 compiled Idol selections with no recorded oracle disagreement.
Including integration controls, it emitted 528 tokens using 336 batched model
forward calls. These numbers measure execution qualification, not accuracy.

All 65 transported files were reconstructed and checked. Independent replay
validated all six SQLite Journals, comprising 188 events and 20 publications,
including the exact request, claim, observation, physical charge and published
decision for each primary path. It recomputed authority revocation, stale
policy withdrawal, source invalidation, restored eligibility and settlement
recovery. Replaying the known settlement twice changed neither the Journal
head nor its physical charge.

Both real models reused the original observation after an unrelated edit and
restart. Revoked authority and stale policy blocked dispatch. Recertification
restored the original observation without model work. Editing the problem
withdrew the old observation and prevented dispatch until context refresh.
Fresh generation after refresh matched a separately cold generation in the
same single-request environment. An injected storage fault retained the known
result and reservation; recovery did not regenerate the model output.

The independent CPU tokenizer check fetched only the pinned tokenizer,
configuration and vocabulary files. All 16 primary and six control prompts
reencoded to their exact recorded IDs, and every output decoded to the exact
recorded text. All 12 downloaded files matched their retained SHA-256 hashes.
No model weights or neural inference were needed for this check.

Sixteen retained full-vocabulary vectors, each with 151,936 candidates, passed
independent integer replay and the existing Lean checker. Original picks and
margins, alternate-weight picks, direct recomputation and sparse reweighting
all agreed. Alternate weights changed two winners; all five applicable
stability bounds held. Real-vocabulary replay exposed the default process
stack limit, so the bridge now uses an explicit 64 MiB child stack while
preserving the inherited hard limit and the caller's limits.

## Verification components

| Component | Check |
|---|---|
| `idol_prlm_verify.py` | Frozen inventory, output/answer binding, online trace consistency and independent retained-vector replay. |
| `idol_control_verify.py` | Exact producer/interpreter identities, cold Journal histories, claims, observations, physical accounting and idempotent recovery. |
| `verify_idol_tokenization.py` | Pinned tokenizer files, source-bound prompt construction, independent token IDs and decoded text. |
| `idol_lean_replay.py` | Actual compiled Idol and existing Lean execution on the retained vectors, original margins and alternate weights. |
| `analyze_idol_hf.py` | Dataset-byte and question/gold binding, independent scoring, DEV policy audit and paired EVAL analysis. |

The source used for main inference passed the complete hosted
[Python and Lean workflow](https://github.com/clpi/deterministic-llms/actions/runs/47796312085).
The local first-cut 85/86 gate log is retained separately and accurately: its
sole source-edit assertion failure was corrected, and the affected controls
were rerun successfully. It is not relabeled as a clean first-cut pass.

The first offline smoke analysis opened retained SQLite files before copying
them, which introduced 12 WAL/SHM sidecars into its input manifest. The corrected
verifier copies literal recorded database bytes before opening SQLite and
replays only that private copy. The final smoke analysis binds exactly the 66
transported bundle files and leaves them unchanged. The initial manifest and
the correction are retained under `local/` as diagnostics; the publication
catalog pins the corrected analysis.

## Reconstructing and checking the published evidence

[`PUBLICATION.json`](PUBLICATION.json) pins each published package by the
SHA-256 of its literal manifest file. The package contains the raw provider
bundle, independent analysis and tokenizer report, and actual native/Lean
replay. Ordered one-MiB parts retain every Journal and trace; reconstruction
checks every part, complete archive, file identity and inventory.

From a Linux checkout of the evidence commit, with Python 3.13 and the project's
Lean 4.19.0 toolchain available:

```sh
python -m pip install -r results/idol-hf-e2e/analysis-requirements.txt
python harness/verify_idol_publication.py --mode python
bash lean/check.sh
python harness/verify_idol_publication.py --mode lean --lean lean/.lake/build/bin/prlm
```

The Python command replays retained integer vectors, verifies pinned source,
dataset and model identities, and recomputes all judgments and semantic
analysis/policy reports. The Lean command reruns compiled Idol and the existing
Lean checker, requiring byte-identical replay inputs and equal semantic
results. Both commands run in CI. Neither repeats neural inference, tokenizer
downloads or the full cold Journal audit. They distinguish an immutable
published result from a future checker executable, whose binary hash can
change on a different build platform.

The corrected smoke package can also be reconstructed directly:

```sh
python harness/idol_evidence.py unpack \
  results/idol-hf-e2e/smoke-v3/evidence /tmp/idol-smoke-restored \
  --manifest-sha256 ee7920b2a8b2924d436f37f768e53e7323ba337bd4901a99f127b7d9aa7cc1ce
```

`/tmp/idol-smoke-restored` must be a fresh directory. This package contains
78 files and 28,607,562 raw bytes, compressed to 12,193,746 bytes across 12
parts. Its analysis manifest has SHA-256
`c489845bae853d1ee3732b63c10f452048cd87133e0bf912c53040ce251f072a`.
The separate tokenizer report is bound by the outer package manifest.

## Accounting and scope

[`BUDGET.json`](BUDGET.json) is the authoritative new-job reservation ledger.
[`ACCOUNTING.json`](ACCOUNTING.json) records its relationship to the previously
authorized campaign. Provider timestamps can tighten a conservative hardware
upper bound; they are not a billing invoice. The token ledger measures actual
emitted output tokens, including EOS and stop suffixes, separately from dollars.

The existing Lean theorems and observed-vector replay concern exact next-token
integer selection at an observed prefix. They do not establish a whole-sequence optimum. All PRLM
steps have live independent-oracle comparisons and trace hashes; only the
predeclared raw subset and control vectors support independent offline logit
replay. Offline checks do not recompute the neural logits. Cold-output equality
is scoped to the tested fixed model, hardware and single-request batching.

The native build record binds the exact compiler binary, Idol source and Wasm
bytes. The existing compiler binary's mapping to its observed dirty source
checkout remains unverified; no compiler-refinement claim is made. Public
hashes establish consistency and reproducibility, not independent provider
authentication. The provider job links and retained live receipts identify the
actual executions observed for this campaign.
