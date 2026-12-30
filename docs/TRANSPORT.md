# Causal transport inside pretrained MLPs

[Per-file results](../out/transport/RESULTS.md) · [Operator](../harness/transport_activation.py) · [Generation](../harness/transport_runtime.py) · [Experiment](../harness/measure_transport.py)

## One bounded operation for token and depth dependencies

Take the intermediate activation x entering each decoder MLP's output
projection, including the product on gated MLPs. Let y be that projection's
output, and r(v) = sqrt(mean(v²) + 1e-8) across channels. Train two matrices
A and B of the same shapes and initialization as the repository's rank-four
MLP LoRA baseline. For layer l and observed token t compute

```text
inject(a, b) = a + (1 - a²) b / 2
u[l,t] = tanh((x[l,t] / r(x[l,t])) A[l])
v[l,t] = inject(u[l,t], u[l,t-1])
h[l,t] = inject(v[l,t], h[l-1,t])
output[l,t] = y[l,t] + strength r(y[l,t]) (h[l,t] B[l])
```

Missing inputs are zero. Both edges use the same parameter-free operation.
The time edge uses the **local** value from the preceding token. This
lets a whole prompt compute that edge by shifting a tensor. Depth carries
the accumulated signal through existing sequential layer execution.
No extra decoder pass, target token, external retrieval or output rescorer
is involved. A stream adds four floating-point values per layer and
sequence to the usual KV cache. A and B are persistent adapter parameters
and are much larger than the stream state. A single static matrix addition
cannot generally implement this history-dependent correction.

For |a|, |b| ≤ 1, the magnitude of the result is at most
|a| + (1 − |a|²)/2 = 1 − (1 − |a|)²/2 ≤ 1. Holding a fixed, sensitivity
to b is at most 1/2. This only bounds the explicit transport edge. It says
nothing about contraction of the transformer, whose x and y can change.

For a fixed layer the RMS norm of h B is convex in h. Every point of the
cube is a convex combination of its 16 corners. Its maximum is therefore
attained at a corner. `envelope()` enumerates those corners in float64.
If the maximum across layers is M, the largest uniform strength in [0,1]
that satisfies this cube bound for budget c ≥ 0 is min(1, c/M), or 1 if
M is zero. The resulting correction RMS is bounded by c times r(y) in
real arithmetic. This is a local bound for the current input to the
projection, with no guarantee on accumulated drift or final logits.

## Reproduce

The complete original state-sharing sweep below covers Pythia-70M.
Only LoRA and warp development trials finished on GPT-2 and SmolLM2
before those jobs stopped. The [new experiment](PREFIX_FIELD.md) evaluates
all three checkpoints on disjoint packages.

Use the same [checkpoint directories](PRETRAINED_ADAPTATION.md) as the
folded experiments. The loader checks the portfolio manifest hashes.
The source manifest uses CPython 3.12.16 Lib files. Point LIB at an
unmodified matching standard library. Use Torch 2.7.1+cpu, Transformers
4.52.4, NumPy 2.2.6 and eager attention. Run from the repository root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
LIB=$(python -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')
python harness/measure_transport.py --model-dir "$MODELS" --model EleutherAI/pythia-70m \
  --stdlib "$LIB" --output /tmp/transport
PYTHONPATH=harness python -c 'from report_transport import Path, render; print(render(Path("/tmp/transport")))'
python harness/test_transport_activation.py
python harness/test_transport_results.py
```

The online controls use a saved development choice. Only the first call
fits the adapter and writes it to a new local safetensors file. It needs
the training sources only. Later invocations validate the stored binding
to the checkpoint and published report and load the adapter. Use trusted
local artifacts. Metadata checks do not authenticate the tensor contents.

```sh
python harness/transport_runtime.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --stdlib "$LIB" \
  --adapter /tmp/pythia-transport.safetensors --budget 0.15 \
  --prompt 'def count(items):' --levels 0 64 128 256 256 0
```

Each tick requests a strength of tick / 256, clipped by the budget. The
first tick processes the whole prompt. Each later tick processes one new
token. Earlier keys, values and activation history remain as written.
Returning to zero stops new corrections and retains their past effects.
Start a fresh stream to erase history. Generation chooses the lowest index
on a tied raw-logit maximum. Use an exclusive frozen CPU float32 decoder,
a fixed batch order and contiguous unpadded tokens. Pass each stream to
`step` at most once because cache updates may mutate storage. Do not change
the model or adapter weights while a stream is live.


## Evidence protocol

Enumerate top-level .py files in the standard library with at least 6,000
bytes and names not starting with an underscore. Sort by SHA-256 of the
UTF-8 filename. Use the first 48 for training, next 12 for development
and next 48 for testing. The [ordered manifest](../out/transport/cpython.json)
pins each file by content. Take the first 97 tokens starting halfway through
each file by Unicode character count, without special tokens. Each method
sees exactly the same tokens for that checkpoint. Different tokenizers
consume different amounts of text, so absolute NLLs are not comparable
across models.

All four fits start at the frozen function. Each trial makes 24 updates
of two documents using AdamW with gradient norm clipped at 1. Check
development loss at 12 and 24 steps. Keep the lowest loss, including
the frozen setting, breaking ties by first visit. LoRA tries .001 and
.004. Warp and the two normalized variants try .004 and .016. The grid
includes the existing folded training rates. Equal trial and update
counts do not imply equal wall time or optimal learning rates.

* **frozen** runs the checkpoint unchanged.
* **warp** learns per-channel input scale, offset and output gain.
* **lora** learns a rank-four update to each MLP output projection.
  Both come from [Fit](../harness/folded_activation.py) and run as
  floating-point hooks. This isolates their operators before folding,
  quantization or composition with a corpus or readout.
* **local** independently trains the normalized nonlinear projection with
  both edges off. It controls for normalization, saturation and capacity.
* **transport** independently trains with both edges on, at strength 1.
* **time**, **depth**, **disconnected** use transport's selected matrices
  and retain only time, only depth, or neither edge at evaluation.

No test score enters selection. Each raw report records the development
traces, file-level loss and counts in manifest order, and one 32-token
cache comparison split into 13, 1, 17 and 1 tokens. CPU durations include
contention from concurrent jobs. They are diagnostics only. These results
cover within-domain next-token prediction on one library. Shared idioms,
file dependencies and possible pretraining overlap limit generalization.
No comparison here establishes code correctness, unseen-project transfer,
latency superiority or leadership over the complete prior portfolio.


## Development selection for deployment

Use `--auto 8` instead of `--levels ... --budget ...` with a separate
adapter path to generate eight tokens using the lowest development NLL.
This follow-up option was added after inspecting early results. It does
not constitute a fifth independent training method or a new blind trial.
The selector takes just the frozen development loss and training traces.
It starts frozen and accepts strict improvements in LoRA, warp, local,
transport order. The choice stays fixed through the entire stream. At
most one adapter is fitted for serving. The original selection experiment
paid for all four fits. This mode runs at the selected setting's full
strength without the optional RMS cap. Selection on these code windows
makes no guarantee about performance on a different domain.
