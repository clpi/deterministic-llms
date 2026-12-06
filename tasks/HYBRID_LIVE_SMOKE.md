# Custom inference integration exercise

The fixed plan in `harness/hybrid_smoke.py` is separate from MATH-500 scoring.
Its canonical plan digest is
`53eb089129df8144ce3544af05c7698b2b388c9df9ae4ff5d645d7f7ed5a7a3e`.
The source commit is published before any paid invocation.

1. A small-only call asks for six times seven with a1,024-token envelope.
2. A cascade asks for the positive root of a fixed quadratic. The cheap stage
   has a512-token envelope, so after one positive-length draw it cannot obtain
   the three votes needed to accept. The runtime reserves8,192 tokens for the
   actual stronger-model call before admitting the cheap stage.
3. A new process repeats that identical cascade using the same SQLite evidence
   store. Its raw observations and decision must equal the cold run; both action
   lookups must hit, with zero new model invocations or generated tokens.

Each case runs in a separate bounded process. Model loading, CPU/GPU setup,
prefill and lookup overhead remain outside the generated-token cost unit; wall
time is reported separately. A failed child yields an incomplete exercise.
Only a complete three-case receipt can pass the audit. A successful small-only
answer is not required to pass the invocation control, and none of the three
cases establish benchmark accuracy or general mathematical correctness.

The worker bundles all raw JSON sidecars, including prompt/output tokens, model
metadata and retained cached observations, inside exact checkpointed JSONL rows.
The independent replay recomputes each shared hybrid decision and both logical
and newly executed token totals. It checks production model pins, final-answer
extraction, context identities, source integrity and exact warm evidence equality.
The outer Hugging Face job owns the paid timeout; this script creates no job.

After receipt retrieval:

```sh
python harness/hybrid_smoke.py audit RECOVERED_DIRECTORY
```

CPU adversarial controls exercise the same audit with injected synthetic model
outputs. Those controls explicitly disable production-model pin checking and
cannot be presented as GPU measurements.
