# Single-pass prediction with reference memory

[Results](../out/continuation/RESULTS.md) · [File split](../out/continuation/sources.json) ·
[Previous switching decoder](BEHAVIOR.md)

The decoder predicts from one frozen checkpoint, a causal prefix and a
reference corpus. It reuses one transformer pass for every readout. It
does not need LoRA, a second KV cache, a verifier or a target at inference.
It does need a token index, additional CPU work and the reference data.
This is a retrieval experiment. The base model alone has less information.

## Use it with your own text

Use the [pinned local model directories](PRETRAINED_ADAPTATION.md).
Pass one or more UTF-8 reference files. Each is indexed independently.
The code coefficients were fitted on Python and may transfer poorly to
other inputs. Evaluate your corpus before using these scores for decisions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CACHE=$(mktemp -d)
python harness/continuation_runtime.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --corpus harness/behavior_policy.py \
  --corpus harness/behavior_tasks.py --index-cache "$CACHE" \
  --prompt 'def identify(table, plan, prior,' --count 12
```

Set `CACHE` to a private writable directory or omit `--index-cache`.
**The index contains reversible token sequences.** Treat it as a copy of
the input. Keep it local to the same authorized reader. A saved index
binds corpus, tokenizer profile and settings. The checksum detects
accidental corruption, with no authentication of a malicious file.
Only open trusted caches. Keep reference data separate from evaluation
data. Never treat a completion as validated executable code.

With no `--corpus`, the first run builds the index from the 96 pinned
Python files. Reusing that index does not require rereading those sources.
Use `--wiki-dir` with the WikiText training file described below to load
the English profile and build its reference memory.

### Streaming API

```python
from continuation_index import Index
from continuation_runtime import Continuation, profile

memory = Index(reference_token_sequences)
stream = Continuation(model, memory, profile(model_name), mode="joint")
next_logp = stream.extend(prompt_ids)
next_logp = stream.step(observed_token_id)
```

The caller loads the unmodified evaluation model and uses the same
tokenizer for references, prompt and output. Input is one unpadded sequence
of Python integers on CPU. The prompt must be nonempty. `extend` starts
one request. Each `step` observes one token and predicts the next.
Use a fresh stream for a new request. The decoder keeps the most recent
352 token positions for local evidence, separately from the model's
ordinary KV cache. Respect the checkpoint's context limit.

| Mode | Evidence and interpretation |
|---|---|
| `joint` | Default. All 59 features, including residual similarity and suffix counts |
| `external` | 44 features, omitting the 15 hidden-state features |
| `local` | 38 features, omitting the 21 conditional reference features |
| `cache` | Tuned convex interpolation with the same two backoff distributions |
| `frozen` | No logit change. The latency study uses a separate direct frozen decoder |
| `protected` | Shorten the joint correction until the frozen greedy choice is preserved |
| `hedge` | Online likelihood mixture of five readouts on the same pass |

The ablations share candidate support and unigram frequencies. In
particular, `local` can see that a token is a candidate and how frequent it
is. Frozen inference is the clean baseline without retrieval. For a strong
control with the same reference information, compare against `cache` and
`external`. A joint win over frozen does not isolate hidden-state effects.

## How the mechanism works

For each position the index stores the preceding context in reverse order,
using offsets into a packed token array. Each document ends with zero
padding and all token codes are offset by one. No query can straddle a file
boundary. Two binary searches find the interval for each successive
matching suffix length in 1, 2, 3, 4, 6, 8, 12, 16 and 24 tokens. The
implementation caches counts by reference interval. The live query text
is never a key in that shared cache.

Local and external retrieval use the same interpolation principle.
For N occurrences with U distinct successors, mix the empirical counts
with the shorter-context distribution using weights N/(N+U) and U/(N+U).
The external path retains the 16 most frequent successors at each depth
and the 16 highest final masses, then renormalizes. Ties use ascending ID.
The local path uses every observed successor. A position j can contribute
only if its token has arrived. Its residual key is at j−1.

The candidate set is the union of the visible tokens, the top 16 model
tokens and the external suggestions. Token identity is shared across
all evidence sources. The readout scores confidence, local surprisal,
frequency, suffix support, disagreement with the base distribution and
similarities at the first, middle and last decoder layers. Learned
logit changes are clipped to [−12,12] in deployment. The largest readout
has 59 fitted coefficients, independent of the vocabulary and width.
The index, KV cache and activation history are additional state.

For each candidate i, let z_i be its base log probability and d_i its
logit change. Outside the set all changes are zero. If B is the untouched
mass, the exact normalizer for the represented scores is

```math
Z=B+\sum_{i\in C}\exp(z_i+d_i).
```

Keep the largest untouched score and its token ID too. This recovers the
global winner even when a correction demotes all candidates. The evaluator
normalizes the frozen row as well. Float32 log-softmax can leave a small
residual in the sum of probabilities. Each score file records its largest
raw discrepancy. A separate probability-space check verifies every
normalized frozen target. Float64 calculations and a real cached replay
cover additional numerical checks. Batch and KV execution can round
differently.

Calibration minimizes regularized conditional log loss with a quadratic
penalty of 12 times half the squared parameter norm. The optimizer uses a
linear change of coordinates from the initial covariance and up to 45
L-BFGS iterations. Only the sparse sufficient statistics participate.
The model parameters never receive gradients. The cache interpolant
uses a fixed two-dimensional weight grid selected on the same fit files.

### A one-pass log-loss safeguard

Hedge starts with probability 1/2 on joint and 1/8 each on frozen,
cache, local and external. After observing a token it multiplies each
weight by the corresponding likelihood and renormalizes. The likelihood
of the stream is therefore the prior-weighted sum of the five complete
stream likelihoods. In exact arithmetic, on any observed sequence

```math
L_{\text{hedge}}\le\min_i\left(L_i-\log w_i\right).
```

Thus the excess over frozen is at most log 8 nats per stream, and the
excess over joint is at most log 2. In the benchmark each 96-token
window resets the weights. Every prefix is checked numerically against
the likelihood identity. This guarantee excludes the earlier two-pass
portfolio, external models and accuracy. The separate protected mode
checks the original greedy token directly.

## Measurement design

* The Python reference index contains the 16 earlier Transformers
  calibration files, the 32 SymPy files previously used for method holes
  and the 48 CPython adapter-training modules. The old method-hole sites
  are therefore inappropriate as held-out tests of this index.
* The fit split comprises 16 other Transformers modules and 16 other
  SymPy modules. In each 352-position window, 128 positions supply
  warmup and 224 supply labels. The two fresh panels each contain 32
  additional files, with 256 warmup positions and 96 scored targets.
  Every window is centered at that checkpoint tokenizer's file midpoint.
  The old 32-file transfer set is reported separately. It was already
  examined during development.
* Eligible source files contain at least 20,000 bytes. The miner excludes
  test paths, avoids previously used model directories and reference
  files, then sorts by SHA-256 of a fixed prefix and the relative path.
  The verifier rejects overlapping file hashes. Different files can
  contain identical spans. The context audit reports positions with
  0–3, 4–11 and at least 12 matched preceding tokens, without consulting
  the predicted token. No claim of pretraining disjointness is possible.
* Ten previous controls use the same adapter and calibration artifacts
  as the [earlier comparison](../out/switch/RESULTS.md). Their scores
  on fresh files come from new forward passes. The historical table
  reuses earlier adapter scores and recomputes frozen inference. The
  selected historical controls did not have the new reference corpus.
  The online portfolio's sequence loss can be reconstructed from the
  eleven inputs, but no mixture of entire-sequence likelihoods can
  exceed the largest constituent likelihood. The live comparison
  executes the two-pass portfolio directly.
* WikiText uses [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)
  at revision `b08601e04326c79dfdd32d625aee71d232d685c3`, raw WikiText-2,
  with attribution to the Wikipedia contributors under CC BY-SA.
  Reference memory uses 600 training articles. The first 24 eligible
  validation and test articles in hashed title order supply fit and
  evaluation windows respectively. Eligibility requires at least
  3,500 characters. The article parser checks split counts, titles
  and document hashes. The test contains 2,304 scored tokens per model.
  This is a sampled article task. Do not compare these numbers directly
  with full-corpus perplexity. The Python-fit control keeps the English
  reference memory while transferring the Python coefficients unchanged.
* CPU timing uses one thread, a short warmup, three rotating orders
  and one prompt from the first fresh Transformers file. It excludes
  model and index loading. The reference machine also ran other work.
  Compare calls, prefill and step timings separately. Index bytes count
  the packed arrays, excluding Python objects, query caches and transient
  construction memory.

## Rebuild

Use CPython 3.12.16, Torch 2.7.1+cpu, Transformers 4.52.4, NumPy 2.2.6,
SymPy 1.14.0 and PyArrow 25.0.1. Match the CPython files in the manifest.
The first two commands below rebuild summaries and run controls without
downloading models. Use fresh private directories for intermediate
activations, the reference files and the output. The data acquisition
step needs network access. All subsequent inference uses local files.

```sh
set -e
python harness/report_continuations.py
python harness/test_continuations.py
CACHE=$(mktemp -d)
DEST=$(mktemp -d)
WIKI=$(mktemp -d)
rev=b08601e04326c79dfdd32d625aee71d232d685c3
for split in train validation test
do
  curl -fsSL "https://huggingface.co/datasets/Salesforce/wikitext/resolve/$rev/wikitext-2-raw-v1/$split-00000-of-00001.parquet" -o "$WIKI/$split.parquet"
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python harness/source_panels.py
for model in EleutherAI/pythia-70m HuggingFaceTB/SmolLM2-135M openai-community/gpt2
do
  python harness/collect_continuations.py --model-dir "$MODELS" --cache "$CACHE" --model "$model"
  python harness/fit_continuations.py --cache "$CACHE" --model "$model" --output "$DEST"
  python harness/score_continuations.py --cache "$CACHE" --model "$model" --output "$DEST"
  python harness/continuation_baselines.py --model-dir "$MODELS" --model "$model" --output "$DEST"
  python harness/continuation_audit.py --cache "$CACHE" --model "$model" --output "$DEST"
  python harness/replay_continuations.py --model-dir "$MODELS" --model "$model" --cache "$CACHE" --output "$DEST"
  python harness/continuation_text.py --model-dir "$MODELS" --model "$model" --data "$WIKI" --output "$DEST"
done
PYTHONPATH=harness python -c 'from pathlib import Path; import sys,report_continuations as r; print(r.render(Path(sys.argv[1])),end="")' "$DEST" > "$DEST/RESULTS.md"
```

The committed evidence includes hashes, coefficients and per-document
metrics. No downloaded books, Python library source, reference indexes,
activations or pretrained weights are included.
