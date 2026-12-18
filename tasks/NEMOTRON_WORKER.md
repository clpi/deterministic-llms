# Bounded Nemotron reasoning backend

This worker is prepared for a separate capability experiment and for ordinary
user questions. It does not create a Hugging Face Job, allocate a GPU, or change
the campaign budget. The implementation has passed synthetic CPU tests; no
Nemotron GPU result is established by those tests.

## Frozen capability population

The [base contract](NEMOTRON_MATH_CONTRACT.json) was frozen before any new-model
generation. Its SHA256 is
`ef4e697a8cfadac7244081b88ed9bef4cfb3bbd743eaffca696d26ce2d945693`.
The [runtime amendment](NEMOTRON_MATH_RUNTIME_AMENDMENT.json) sets both batch size
and the vLLM sequence limit to 32, with SHA256
`084e62227f737efb875aa94a1290cec607141ee9f1e98db36cef14d7f02789a0`.
It preserves the declared model, prompts, token limits, regimes, and question
populations. The correction from 11,232,313,344 to 11,232,346,112 estimated bytes is
arithmetic; no measured model result informed it.

| Phase | Population | Sampling | Maximum generated tokens |
| --- | --- | --- | ---: |
| smoke | indices 0,127,255,383 under each regime | greedy and T1/top_p.95 | 65,536 |
| primary | all 500 original indices | greedy, reasoning enabled | 4,096,000 |
| secondary | fixed 100 indices divisible by 5 | T1/top_p.95, seed1729+index | 819,200 |

Each response is capped at 8192 generated tokens, including reasoning. The
maximum context is 16,384 tokens; a question that cannot fit alongside the full
output reservation is rejected rather than truncated. Smoke is for runtime,
truncation, and timing only. Its batch 4 timing does not measure batch 32
throughput. The secondary phase requires a separate explicit budget reservation.

The dataset is the pinned HuggingFaceH4/MATH-500 revision
`6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, exact JSONL SHA256
`35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`.
This is an already reused benchmark. No fresh generalization or SOTA claim
follows from this experiment. The previous Qwen CPU/GPU experiments remain
separate cohorts.

## Model and runtime

The public model is
[`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16),
revision `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`. The worker downloads this
snapshot with `token=False`, records every downloaded model/code/tokenizer file
hash, and uses its pinned chat template with `enable_thinking=True`.

The immutable container is:

```text
vllm/vllm-openai@sha256:8c9aaddfa6011b9651d06834d2fb90bdb9ab6ced4b420ec76925024eb12b22d0
```

The amd64 manifest is
`sha256:06f9f0d5c7cb079504615c51dab70cd18abbf609d1358b940172181ac0a92efa`.
[The image receipt](NEMOTRON_IMAGE_RECEIPT.json) records the public registry
response. The runtime checks vLLM 0.15.1 and records the installed torch,
transformers, CUDA, and GPU versions. Those are local process receipts; they do
not independently attest which provider image was used.

The [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16)
recommends vLLM 0.15.1 or later and float32 Mamba SSM cache. This worker uses the
native offline `LLM.generate` interface with BF16 model weights, float32 SSM
state, no prefix caching, and eager execution. It starts no API server and
exposes no port. HF Jobs
[executes a supplied command directly](https://huggingface.co/docs/hub/jobs-serving);
there is no extra `entrypoint` argument to invent.

The architecture estimate uses four attention layers, eight KV heads with
128 dimensions, and 21 Mamba layers with 96 heads, 80 dimensions, and 128 state
elements. At 32 sequences and 16,384 context tokens, the estimated persistent
KV+SSM state is 10.46 GiB, plus about 7.95 GB of weight files. This excludes
convolution state, activation workspaces, allocator padding, CUDA allocations,
and temporary loading. It is a sizing estimate, not a successful capacity test.
Sources: the
[pinned configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/config.json)
and the [NVIDIA architecture article](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b).

The model card's MATH-500 95.4% is context only. Its exact benchmark output cap
and sampling population were not established here, so it is not a matched
baseline for greedy 8192 or this fixed 100 sampled cohort.

## Source-pinned entry point

After an explicit provider timeout reservation and publication of the worker
source, use its exact 40-character commit in the pinned image:

```sh
python -u harness/nemotron_run.py SOURCE_COMMIT \
  --phase smoke --attempt-id nemotron-smoke-001 \
  --outdir /tmp/nemotron-smoke --seconds 900 \
  --export-mode checkpoints
```

This example is a worker command, not a paid launch. The provider's timeout must
cover source download, model startup, inference, transport pacing, and shutdown
grace. `--seconds` is a cooperative between-batch limit; the bootstrap also
terminates the process group after a bounded grace interval. A provider hard
kill can prevent terminal export. A token reservation is not a dollar charge.
Actual billing remains unknown until provider evidence is available.

The bootstrap downloads only the named source dependencies from the exact
public Git revision, records their hashes, and runs the isolated checkout.
The worker verifies that file manifest before importing the model backend.
Repeated use of an existing output directory is rejected. A new attempt ID and
fresh output directory are required for a new run.

## Incremental transport and validation

`nemotron.jsonl` contains the exact raw response rows. Each completed batch
atomically replaces the cumulative file and updates `RUN.json` before emission.
The worker then calls the existing `hf_checkpoint_stream.emit_checkpoint`
helper. Its independently hashed parts are at most 480 KiB compressed and 80 log
lines, paced 30 seconds apart. A continuously polling collector must retrieve
them while the job is active; no indefinite provider log retention is assumed.
Pacing time counts toward the runtime reservation. A final terminal frame binds
the full raw file, all metadata files, source revision, attempt ID, and completion
state. The existing collector requires no Nemotron-specific transport change:

```sh
python harness/hf_checkpoint_stream.py ingest FRAMES SAVED_LOG_1 SAVED_LOG_2
python harness/hf_checkpoint_stream.py assemble FRAMES RECOVERED_RUN
python harness/nemotron_eval.py validate RECOVERED_RUN --dataset math-test.jsonl
```

The scientific validator independently checks exact phase IDs, dataset identity,
model/runtime/source receipts, every prompt/output token count, fixed sampling
and seed, answer extraction, row hashes, and the batch reservation ledger. Failed
or unresolved batches retain the full 8192 per-question token charge and contain
no fabricated response row. Complete 500 is asserted only when every prescribed
row exists and the run completed. `--allow-partial` is an explicit collector
option; partial metadata never becomes a complete benchmark result.

The optional `--export-mode logs` uses a single final archive capped at 16 MiB
compressed. It is suitable only when that transport is known to fit. If export
fails, the worker attempts a small metadata-only failure receipt, and the
scientific validator still requires the missing raw rows. `--export-mode local`
keeps files only; `--require-mounted-output` additionally checks for an observed
mount, without attesting remote persistence.

## Offline scoring

Generation sees question identifiers and problem text only. Gold answers enter
only the separate scoring command, after receipt validation:

```sh
PYTHONPATH=/path/to/math-verify-0.8.0-dependencies \
  python harness/nemotron_eval.py grade RECOVERED_PRIMARY --dataset math-test.jsonl

PYTHONPATH=/path/to/math-verify-0.8.0-dependencies \
  python harness/nemotron_eval.py grade RECOVERED_SECONDARY --dataset math-test.jsonl \
  --paired-primary RECOVERED_PRIMARY
```

The answer extractor requires a final segment after `</think>` and takes its
last balanced boxed expression. It does not score a box found only inside an
unfinished reasoning segment. Truncated generations are retained, counted, and
judged according to the frozen rule; missing final answers are incorrect.
Paired reporting requires complete primary 500 and secondary 100 with identical
source/model/protocol pins and distinct run identities. All 100 paired outcomes,
including failures, are reported. No policy is selected from these labels.

## Reusable custom-question Action

Custom input uses the separate
[custom contract](NEMOTRON_CUSTOM_CONTRACT.json), exact SHA256
`7b8d97c1c9a3fab9ea1f6ff3cb2f68153f94999f0032df886b6b48593b3f9ef7`.
It accepts one to 500 UTF-8 JSONL records with exactly two nonempty string fields:

```json
{"id":"invoice-example","problem":"What is 6 multiplied by 7?"}
```

Unexpected fields, duplicate IDs, and oversized inputs are rejected. Exact
input bytes, ordered question identities, regime, and custom protocol are
bound into provenance. The file is retained as `INPUT.txt` so the generic
metadata transport preserves the exact JSONL bytes. Custom runs use
`--phase custom --input-jsonl questions.jsonl --regime greedy`; their output
cannot enter the MATH scoring command.

For the shared runtime:

```python
from nemotron_eval import LazyVLLMBackend, make_answer_action

backend = LazyVLLMBackend(receipt_directory="new-strong-sidecars")
action = make_answer_action(
    backend,
    {"id": "q0", "problem": "What is 6 multiplied by 7?"},
    index=0,
    action_id="q0:strong",
)
# Give action to selective_policy.decide or hybrid_solver.decide.
# Model loading and generation happen only inside the admitted callback.
```

The returned `Action` reserves 8192 generated tokens. Its successful callback
returns `AnswerObservation`, a frozen subclass of the shared `Observation`, with
actual consumed tokens, exact stripped boxed answer/key, raw row, prompt-token
count, and measured wall time. Symbolic equivalence is not consulted. Invalid
or missing final answers remain abstentions for the shared scheduler.

`backend.metadata` retains model, runtime, and file hashes; `backend.observations`
retains successful raw callback receipts. When requested, each callback also
writes an atomic sidecar. The loader runs once, lazily, after the scheduler has
admitted the action. A caller that explicitly budgets startup separately may
instead call `load_backend(c, receipt_directory)`, then reuse the resulting
`VLLMBackend`. Neither interface creates a provider job or uses gold labels.

## Validation performed

```sh
python -m unittest discover -s harness -p test_nemotron_eval.py -v
```

The 18 synthetic CPU tests cover the 500-row phase boundary, fixed 100 pairing,
label rejection, lazy scheduler integration, recorded reservations before
execution, successful token refunds, full failure charges, context and token
overruns, missing completions, prompt/sampling/provenance tampering, custom
scope isolation, source-file tampering, and the actual 500-row checkpoint
emitter/collector/validator round trip. They download no model and establish
neither runtime throughput nor benchmark accuracy.
# Runtime safety correction after source7b

An observed generated-token overrun raises the shared `ContractViolation`
exception through both the vLLM adapter and the raw-row validator. The scheduler
must not convert known excess consumption into an ordinary failed call charged
only its8192-token reservation. An oversized token list is checked before other
row errors so a contradictory reported count cannot mask it. The worker retains
an incomplete `CONTRACT_VIOLATION` batch receipt with uncertified, unresolved
actual consumption and aborts that phase.

This correction changes future runtime failure behavior only. Previously
generated source7b artifacts and their source hashes remain intact; scientific
reproduction can use the exact7b Git snapshot and compare its validated output
with the current stricter validator. No model, prompt, sampling, token limit,
or successful-generation output is changed by this correction.

