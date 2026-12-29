# Learned activation changes with one decoder pass

[Results and paired intervals](../out/folded/RESULTS.md) ·
[Activation compiler](../harness/folded_activation.py) ·
[Live inference](../harness/folded_runtime.py) ·
[Grouped likelihood](../harness/causal_readout.py)

The activation parameters in the earlier [deep search](DEEP_RECONFIGURATION.md)
were deliberately small families of hand-written programs. Here every channel
of every decoder MLP gets its own trainable slope, offset and gain. Learning is
offline. Serving the resulting settings costs one model pass per prefix. It
requires neither optimization on that prefix nor evaluating a family of
candidate networks. Changing settings can require replacing projection tensors.

## Run the saved settings

Use [the pinned checkpoint directories](PRETRAINED_ADAPTATION.md) on CPU.
The artifact stores learned changes only. It requires the matching checkpoint,
tokenizer and vocabulary partition. The measured environment was Python 3.12,
Torch 2.7.1+cpu, Transformers 4.52.4 and PyArrow 19.0.1 on a little-endian host.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python harness/folded_runtime.py --model-dir "$MODELS" \
  --model HuggingFaceTB/SmolLM2-135M --prompt 'The history of flight' \
  --levels 0 128 256 256 256 0
```

The command emits six greedy tokens. Each level is an absolute tick between
zero (unmodified) and 256 (the published recipe). Intermediate levels round
the scaled channel coefficients to integer ticks, scale the low-rank update
and interpolate the readout correction in logit space. Each change recomputes
the observed history while keeping previous token identities. Scores use the
existing fixed-point decision grid with lowest-ID tie breaking. The live
object caches its most recently compiled nonzero level. Use exclusive access
to a frozen eval-mode model. Recreate the object after changing model weights.

Pass `--pin-mib 1024` to prepare the requested levels before generation.
The Python interface is `live.prepare(levels, budget_bytes)`. It checks the
replacement tensor budget before allocating. Inputs outside the prepared set
are rejected until `live.clear()`. Zero is always available. The budget
covers persistent replacements, excluding scratch space and the base network.
For the switch benchmark both paths first warm the model and constructors.
Then the ordinary path regenerates eight tokens, alternating 128 and 256.
The prepared path follows on the same prompt after clearing cached levels.
We charge its setup separately and compare every next-token logits vector.
This is a single paired CPU trial and does not measure a latency distribution.

For deeper interventions, pass a PretrainedAtlas and a Live object bound to the
same checkpoint to RecipeDecoder. This composes the recipe with arbitrary
finite register programs and existing guarded or schedule solvers. The recipe
weights are installed first, then the Atlas state and program hooks. Causal
readout calibration follows the Atlas readout. An optional `suffix` argument
adds the corpus head after that correction at level 256.

The switch records also check the nine programs from the earlier deep
experiment under the full learned recipe. These include branches through
every activation, intermediate residual edits and final residual changes.
Each shared logits tensor is checked against an independent full run.
An inverse query for the last branch’s next token must return precisely the
matching branches. A change in logits need not change the greedy token.
Block counts include the shared baseline and exclude the output head.

```python
from deep_reconfiguration import Edit, inverse
from folded_runtime import RecipeDecoder

decoder = RecipeDecoder(realizer, live, level=256)
p = (Edit(2, "", (("tanh",0), ("const",4), ("mul",1,2), ("add",0,3))),)
logits, work = decoder.shared(ids, [(), p])
result = inverse(decoder, ids, [(), p], [None, desired_token], budget=2)
```

## Lowering the nonlinearity

Let the input projection be Wx+b, the pointwise nonlinearity be φ, and the
output projection be D. The learned response is

\[
  g\odot\phi(s\odot(Wx+b)+t).
\]

Warp.program emits ordinary [register edits](DEEP_RECONFIGURATION.md) with
coefficients rounded to multiples of 1/256. Warp.compile instead multiplies
the rows of W by s, changes the bias to s⊙b+t, and scales the columns of D by
g. For SwiGLU the input transformation acts on the gate projection. The gain
commutes with multiplication by the other branch. GPT-2 stores projection
matrices in the opposite orientation. The compiler handles this explicitly.
For the coupled recipe D includes the low-rank update before column scaling.

The transformation is algebraically exact over real numbers. Matrix
multiplication in floating point changes the rounding order. We evaluated
the materialized network itself and checked raw logit drift and changed
argmax decisions against the register implementation on four guard passages
per model. The compiled result defines the served function. Use the ordinary
interpreter when bitwise identity with the original operation order matters.

Each saved recipe contains signed 16-bit tick arrays, per-matrix symmetric
8-bit projection factors with scales and float32 readout coefficients.
Compression is lossless after quantization. The runtime checks the model
identity, vocabulary partition and sizes, then reconstructs coefficients.
It retains the original parameters for rollback. Reserving the replacement
weights costs more memory than storing the recipe on disk.

## Learning a causal readout

An offset for each candidate token consists of a spelling-class bias, an
interaction of that class with the current input class, and a linear
combination of nonlinear recurrence features for previously observed tokens.
Classes use the tokenizer spelling, including leading spaces, case, digits
and punctuation. Features include earlier surprisals, recurrence count, lag,
suffix matches and the current model distribution. No feature reads a later
outcome. Tests compare every prefix to truncated execution.

At a prediction boundary, split the base probability mass into one slot per
seen token and one per class for all remaining tokens. If slot j has total
mass mⱼ and shared logit change dⱼ, the change in next-token loss is

\[
  \log\left(\sum_j m_j e^{d_j}\right) - d_{\text{target}}.
\]

This is an exact reduction of the likelihood. All offsets within an unseen
class coincide. A seen ID has exactly one owner, its first occurrence.
Optimization can discard the original vocabulary-sized logits after this
reduction. We fit the regularized objective by L-BFGS. Tests compare both
the objective and gradients with the dense vocabulary calculation. During
inference, the same learned offsets are added to the actual logits.

## Experimental contract

* Use the pinned WikiText-2 raw validation and test splits. Each passage is
  900–1299 characters. Exclude all 16 prior deep benchmark test rows. Select
  midpoint-spaced rows and interleave four groups for a deterministic panel.
  The 80 validation passages split into 64 fit passages and 16 guard passages.
  Each test panel uses identical texts across models and identical token IDs
  across methods on each model.
* Training sees all 127 next-token transitions per fit passage. The guard
  selects a checkpoint after 0, 8, 16 or 32 AdamW steps with batch size two.
  The frozen model is the zero-step option. Warp and gain use learning rate
  0.004, rank-four LoRA uses 0.001, and the four-token continuous prompt uses
  0.02. LoRA edits every MLP output projection. Gain edits each intermediate
  channel. These are validation-trained controls, distinct from the earlier
  two-step, per-prompt baselines.
* The coupled recipe uses both independent fits. On the same guard choose
  the lowest NLL of four activation and projection scale pairs, (0.25, 0.875),
  (0.5, 0.5), (0.625, 0.625) and (0.875, 0.25). Evaluate the actual compressed
  coefficients. Fit a separate readout on the fit split for each base,
  including the unmodified model. The combined fit has higher total cost
  than either individual fit.
* The longer panel evaluates 12 variants on 64 test passages with 64
  teacher-forced targets per passage. The shorter panel reruns 24 earlier
  procedures on the first 16 of those passages. Each evaluation uses
  positions 64–127 of the first 128 tokens without special tokens. Top-1
  uses the largest probability. Online comparators may also fit on their
  observed prefixes. They do not have the additional domain fitting used
  by the new offline methods. The six portfolio variants use the fixed
  configurations selected by their original validation runs.
* The transfer comparison separately reruns both saved variants and the
  unmodified checkpoint on all archived PORTFOLIO, PROJECTION and ADMITTED
  inputs from commit 32279930af259682a2d5d5dade031a5665dbe057. It also covers
  CORPUS_FIELD, CORPUS_CONFIRM, JOINT_COMPUTATION and RESPONSE_FIT at
  2c9da8bef7eeb0c3a52f052d5f07021908d2c881. Those methods include external
  corpus retrieval. The variant without a suffix head uses only validation passages. Input tokens,
  frozen-model loss and top-1 counts must agree before comparing the
  archived methods. The replay uses the original cross-entropy or softmax
  scorer at its recorded precision, with a tolerance of 0.0002 on the sum of
  64 frozen losses and exact agreement on the number correct. These prompts were already used in prior experiments.
* Process CPU time on the longer panel covers a forward pass, optional
  readout and scoring. Raw and corrected variants share a forward, charged
  to each. Execution order rotates within each group. Benchmark processes
  overlapped on the host. Wall times are diagnostic. Setup, fitting and
  compiling a new level are outside steady-state latency. Teacher forcing
  on fixed windows does not measure streaming throughput.
* Bootstrap intervals use 10,000 paired passage resamples with seed 36.
  The best comparator is selected by observed NLL among the frozen,
  prompt, gain and LoRA variants with or without correction. Intervals
  are descriptive and unadjusted for multiple comparisons. Tokenizers
  differ across models. These data cover short English Wikipedia passages
  on three checkpoints. They do not establish out-of-domain quality,
  optimality, or leadership over every adaptation method.

## Optional training-corpus evidence

The longer comparison exposed a GPT-2 loss gap against calibrated continuous
prompts. This motivated a separate experiment. Build a SuffixAtlas on the
pinned WikiText-2 raw **train** parquet, treating each row as an independent
document. At each position, group each candidate according to its longest
visible suffix match (up to six tokens), count support, empirical lift over
its corpus unigram and ratio to its model probability. There are 81 possible
combinations plus an unmatched group with offset fixed at zero. Use the same
grouped likelihood as above, with a squared penalty of twice the sum of
squared offsets. Fit one vector for the frozen decoder and one for the full
recipe on all 40 validation rows of length 1,300–1,399 characters, separate
from the earlier 80. Each head sees only its own model's probabilities.

To generate with this additional correction, use the pinned train file.
The loader checks its hash, token count, checkpoint and recipe. The saved
combined head was fitted at level 256. The CLI rejects other levels in this
mode. The head requires building and retaining the corpus index.

```sh
python harness/folded_runtime.py --model-dir "$MODELS" \
  --model EleutherAI/pythia-70m --prompt 'The history of flight' \
  --levels 256 256 --train-corpus "$TRAIN_PARQUET"
```

The follow-up evaluates four variants on all 32 test rows of the same length
range. This set is disjoint from the original 64. Three rows (1450, 2293
and 3363) also occur in the separate JOINT_COMPUTATION and RESPONSE_FIT
archives, so both the 32-row panel and its 29-row subset are reported. The
64-row replay is exploratory because it informed the choice to try counts.
No suffix-head parameters were fit on test targets. These comparisons have
different corpus access and calibration budgets. The timed suffix trials
charge the model forward to both variants and exclude building the index
and fitting the head. The frozen and combined paths share a query cache
with the frozen path evaluated first. Use timings only as diagnostics.

## Reproduce

The commands below assume local checkpoints and the three pinned parquet
files. Fit artifacts can stay in a temporary directory. The report checks
the saved evidence without needing checkpoints. For a new transfer run,
use the archived inputs at the indicated commit. The published corpus
timings use its faster suffix lookup cache. The same counts can also be
queried with the earlier implementation. The offline checker verifies the
SHA-256 of the source records and the canonical projection of the archived
scores against ARCHIVES.json when the external panels are absent.

```sh
for phase in reference deep portfolio fit controls folded
do
  python harness/measure_folded.py --model-dir "$MODELS" --phase "$phase" \
    --validation "$VALIDATION_PARQUET" --dataset "$TEST_PARQUET" \
    --artifacts /tmp/folded-fit --output /tmp/folded-run
done
python harness/measure_switch.py --model-dir "$MODELS" --directory /tmp/folded-run
python harness/folded_suffix.py --model-dir "$MODELS" --train "$TRAIN_PARQUET" \
  --validation "$VALIDATION_PARQUET" --dataset "$TEST_PARQUET" --directory /tmp/folded-run
git archive 2c9da8bef7eeb0c3a52f052d5f07021908d2c881 out/pretrained-adaptation | tar -x -C /tmp/folded-run
cp out/folded/ARCHIVES.json /tmp/folded-run/
python harness/transfer_folded.py --model-dir "$MODELS" --dataset "$TEST_PARQUET" \
  --train "$TRAIN_PARQUET" --archive /tmp/folded-run/out/pretrained-adaptation --directory /tmp/folded-run
python harness/report_folded.py --directory /tmp/folded-run
python harness/report_folded.py --check
python harness/test_folded.py
python harness/test_folded_results.py
```
