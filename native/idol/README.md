# Compiled Idol PRLM selector

`select.id` implements the complete token selection calculation in Idol. The
checked-in `select.wasm` is emitted by the Idol compiler's WebAssembly backend,
then executed by Wasmtime 51.0.0 inside the model worker. It is a compiled Idol
WebAssembly library. It is not a native ELF executable, a handwritten Wasm
replacement, or a Python selection routine presented as Idol.

For token `t`, the program calculates the exact integer score

```
score[t] = base[t] + sum(features[t, axis] * weights[axis])
```

It scans every token and retains the best two candidates. Higher scores win;
equal scores retain the lower token ID. The result includes both IDs and
scores, the exact score margin, and the number of visited tokens. A positive
margin establishes a unique maximizer of this supplied integer objective.
It does not establish answer correctness or the quality of the axis features.

The host owns model inference, quantization, axis names and feature production.
The compiled program owns score accumulation and selection. Replaying the same
captured base scores under changed axis weights requires no new model call.
The full vocabulary scan does not claim bounded-search work savings.

## Python API

Install `wasmtime==51.0.0` in the model environment, alongside NumPy. With
`harness` on the Python import path:

```python
import numpy as np
from idol_native import Selector

selector = Selector()
base = np.array([9, 7, 9, 8], dtype=np.int64)
features = np.array([[0], [3], [0], [1]], dtype=np.int64)
weights = np.array([1], dtype=np.int64)
assert selector.select(base, features, weights) == {
    "token": 1, "score": 10,
    "runner_up_token": 0, "runner_up_score": 9,
    "margin": 1, "unique": True, "visited": 4,
}
```

`Selector(root=...)` accepts a repository root. Instances reuse linear memory
and serialize calls; instantiate once per worker. `selector.identity` returns
the source, artifact, build record, compiler, and execution engine identities
for the worker's evidence record.

For one candidate, its token is the unique winner and the wrapper returns
`None` for `runner_up_token`, `runner_up_score`, and `margin`. An empty candidate
set is refused. Zero axes is permitted and gives the stable argmax of the
supplied quantized base scores.

## ABI and arithmetic envelope

The module exports `memory` and `idol_select__select`. The latter takes six
`i64` parameters: base pointer, feature pointer, weight pointer, token count,
axis count, output pointer. Pointers are byte offsets into linear memory.
Arrays contain contiguous little-endian signed 64-bit integers. Features are
stored in token-major order. Idol's source indexing is one-based; returned
token IDs are zero-based. The six output cells are token, score, runner-up
token, runner-up score, margin, and visited count.

The native function returns status 0 on success. Status 1 rejects counts,
2 a weight, 3 a base score, and 4 a feature. The wrapper validates array rank,
shape, signed 64-bit dtype, and the same numeric bounds before invoking it.
It also bounds host input memory and rejects mismatched artifact hashes.

| Quantity | Accepted envelope |
|---|---|
| Token count | 1 through 1,048,576 |
| Axis count | 0 through 64 |
| Absolute base score | At most 2^40 |
| Absolute feature or weight | At most 2^20 |
| Total input cells | At most 16,777,216 |

Consequently each score has absolute value at most `65 * 2^40`, and a margin
is at most `130 * 2^40`. Both fit in signed 64-bit arithmetic. The worker must
reject out-of-envelope inputs rather than silently saturating or wrapping.

The compiler emits five WASI imports as part of its library form. Every host
implementation supplied by the wrapper always traps; the selector's valid
execution never uses them. No filesystem, process, stdin, stdout, or network
capability is granted to this module.

## Provenance and rebuilding

`SOURCE.json` binds the exact source and artifact bytes, command, compiler
binary hash, compiler-reported source-law identity, ABI, and runtime version.
The compiler executable was observed in a `clpi/idol` checkout at
`65b3899fb43f61793679cac036acd2a893bd79de`, which contained uncommitted changes.
Its correspondence to that source tree has **not** been independently rebuilt
or established. The record explicitly marks that source-to-compiler-binary
mapping as unverified. The exact compiler-binary-to-selector-artifact relation
is checked by rebuilding and comparing emitted bytes.

With that exact compiler executable available:

```sh
python3 native/idol/rebuild.py --compiler /path/to/idol/zig-out/bin/idol \
  --lock /path/to/idol/tools/node/dev/idol-lock
```

The helper checks the executable's hash before and after compilation, compiles
a temporary `select.id` with `--backend=wasm --lib --no-cache`, and requires the
result to match the committed artifact. It does not modify the Idol checkout.
The model job needs the committed source, artifact, and build record; it does
not need the compiler or a checkout of Idol.

Run the independent oracle and boundary controls with:

```sh
PYTHONPATH=harness python3 -m unittest -v test_idol_native
```

These controls compare the executed compiled program against an independent
Python-integer ordering specification, including ties, singleton domains,
integer limits, changed weights, concurrent reuse, and source/artifact damage.
The HF run must separately establish real-model behavior and task utility.
