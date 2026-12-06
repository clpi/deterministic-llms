# A bounded solver for new math problems

`hybrid_live.py` exposes a command and Python API for new input problems. It runs
small-model reasoning lazily, accepts a qualifying answer, and escalates an
abstention to the pinned Nemotron model. Both stages use the same `Action`,
`Observation`, and budget validator as the benchmark policy runtime.

The live cheap adapter currently uses chain-of-thought samples only. It does not
execute generated programs. The MATH replay also has PAL observations, so its
calibrated routes and accuracy figures do not automatically transfer to this
custom adapter. Every custom receipt records this distinction.

## Run

Use a CUDA environment with the model dependencies in the immutable image
recorded in `tasks/NEMOTRON_IMAGE_RECEIPT.json`:

```sh
docker run --rm --gpus all -v "$PWD:/work" -w /work \
  --entrypoint /usr/bin/python3 \
  vllm/vllm-openai@sha256:8c9aaddfa6011b9651d06834d2fb90bdb9ab6ced4b420ec76925024eb12b22d0 \
  harness/hybrid_live.py \
  --problem 'Find the positive solution of x^2 - 5x - 14 = 0.' \
  --id example:quadratic --outdir out/custom/quadratic-1 \
  --cache out/custom/evidence.sqlite
```

Use a fresh output directory for each invocation. `--problem-file` accepts a
UTF-8 problem file. `--mode small_only` and `--mode strong_only` expose the fixed
component baselines; the default is `cascade`. `--small-budget` defaults to1024
generated tokens. The default total reservation is9216 for the cascade,8192 for
strong-only, and the small budget for small-only. An explicit `--budget` may
constrain the total, but a cascade must reserve its entire8192-token fallback
before executing cheap work.

The official image has `/usr/bin/python3`; it does not promise a `python` alias.
If CUDA error803 occurs, run `harness/cuda_driver_probe.py --torch` in that same
container/host environment before downloading models. The probe records the
actual driver libraries and tests default and host-directory-first environments
in separate processes. `tasks/NEMOTRON_CUDA_DIAGNOSIS.md` explains when applying
the reported `LD_LIBRARY_PATH` is justified. The probe does not itself certify
model kernels or memory capacity.

## API

```python
import sys
sys.path.insert(0, 'harness')
from hybrid_live import solve

result = solve(
    'Find the positive solution of x^2 - 5x - 14 = 0.',
    'example:quadratic',
    'out/custom/quadratic-2',
    cache_path='out/custom/evidence.sqlite',
)
print(result['decision']['answer'])
print(result['decision']['consumed_cost'])       # policy's logical charge
print(result['incremental_reuse']['new_consumed_cost'])
```

A warm cache can supply the same realized observations without loading either
model. The policy retains each original observation's token charge and evidence
identity. The separate new-execution counter records avoided work; cache hits
cannot act as additional independent votes. If a backend raises an ordinary
execution failure, its full bound is charged conservatively. A contract
violation or corrupt cache aborts, so the program cannot falsely certify a cap.

Changes to the input, identity/seed, relevant model/source pins, invocation, or
cost unit invalidate the matching action. Changes outside its declared
dependency closure do not. Context and receipts remain available for replay.
See `LIVE-INFERENCE.md` for the task-independent API and its dependency contract.

## Retained output

| File | What it records |
|---|---|
| `REQUEST.json` | Input, pinned models, exact policy, budget, custom scope |
| `CONTEXT.json` | Immutable dependency graph when reuse is enabled |
| `small/call-*.json` | Newly generated prompt/token IDs, output/token IDs, seed, answer, cost and model metadata |
| `strong/call-*.json` | Newly generated strong-model observations |
| `cache/*.json` | The full retained observation and the current hit/miss event, including original raw token evidence |
| `RESULT.json` | Accepted answer or abstention, origin, both stage charges, runtime, and incremental accounting |

Qwen is pinned to `Qwen/Qwen3-1.7B-Base` revision
`ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, float32 with TF32 disabled. The adapter
verifies the declared weight hash and checks prompt tokens plus512 against its
context limit before generation. Each action generates at most512 tokens.
Nemotron uses the model, tokenizer, image, prompt template, dtype, sampling and
8192-token output ceiling in the frozen Nemotron contracts. Public model
downloads use `token=False`; these commands create no provider job or server.

## What the result establishes

An accepted answer satisfies the configured operational acceptance rule. It is
not a proof of mathematical correctness. Raw observations, context identity,
budget accounting and cache integrity can be inspected separately. Logical
generated tokens are not dollars or GPU time, and tokens from different model
sizes do not have equal hardware cost. The receipts keep model-specific charges
and measured runtime rather than asserting those equivalences.

CPU controls exercise the entire custom path with injected backends: small-only
acceptance, strong escalation, strong-only mode, prompt overflow rejection,
receipt preservation, and a cold-to-warm run that skips both model loaders. Real
GPU qualification is recorded separately by the campaign; a mock control is not
reported as a model benchmark.
