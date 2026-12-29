# Nonlinear reconfiguration on pretrained decoders

The same program can replace a nonlinearity, reweight a projection, gate a
residual stream or compose those changes across every block. It can be
evaluated for one sequence, shared across branches, changed between generated
tokens or inverted subject to other prompts. All results here use the existing
GPT-2, Pythia-70M and SmolLM2-135M adapters.

[Measurements and paired comparisons](../out/deep/RESULTS.md) ·
[Decoder implementation](../harness/deep_reconfiguration.py) ·
[Live schedules and inverse queries](../harness/steer_pretrained.py)

## Reproduce an actual guarded query

Use the local checkpoints described in [pretrained adaptation](PRETRAINED_ADAPTATION.md).
Each model directory must include identity.json and exactly the tokenizer, config
and weight files identified by the original pretrained results. The harness
checks every SHA-256 before loading, runs offline in eval mode with eager
attention and disables the KV cache. The experiment environment used Python
3.12, CPU Torch 2.7.1, Transformers 4.52.4 and PyArrow 19.0.1.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python harness/test_deep_reconfiguration.py
python -c 'import json; print(json.dumps(json.load(open("out/deep/gpt2-steering.json"))["query"]))' > /tmp/goal.json
python harness/steer_pretrained.py --model-dir "$MODELS" --model openai-community/gpt2 /tmp/goal.json
```

Extract the schedule field in place of query to replay live switching.
Extract dynamic to synthesize a minimum-cost schedule. To
construct all three examples again run the following command.

```sh
python harness/measure_deep_steering.py --model-dir "$MODELS" --output /tmp/reachability
```

These are reachability checks. The generator enumerates a fixed grid on probe
prompts to construct a changed next-token goal and an unchanged guard. It checks
the returned minimum cost against that independent cold table. It also executes
a schedule with persistence, prospective switching and retroactive replacement.
The constructed goals measure controllability only.

## Execution model

Each edit addresses a zero-based block and a relative module path. The empty
path is the block output. The empty path at block count is final normalization.
A hook edits the first floating sequence tensor of shape batch × time × channels.
The supported implementations expose modules such as GPT-2 mlp.act, Pythia
attention.query_key_value and Llama mlp.gate_proj. Fused kernels that bypass a
selected module, shared invocations and incompatible widths fail explicitly.
Use the model exclusively during execution. Hooks are temporary and cleaned
up on exceptions.

The program is a flat register sequence with no fixed instruction depth.
Register zero is the scoped output. Each instruction appends a value and
the final register supplies the replacement. Constants and vector entries
are integer multiples of 1/256. Named parameters become constants before
execution. For example, this Python snippet replaces GELU with a tunable
mixture of the original response and a gated input on a slice of GPT-2.

```python
from deep_reconfiguration import Decoder, bind
from steer_pretrained import Stream

d = Decoder(realizer)  # existing PretrainedAtlas, optional fixed Atlas state
code = (("input",), ("sigmoid",1), ("mul",1,2), ("sub",3,0),
        ("param","mix"), ("mul",4,5), ("add",0,6))
plan = [(i,"mlp.act",code,dict(channels=(0,128))) for i in range(d.depth)]
programs = [bind(plan,{"mix":v}) for v in (0,64,128,256)]
logits, work = d.shared(ids,programs)
stream = Stream(d,ids)
a = stream.step(programs[1],retroactive=True)
b = stream.step(programs[2])
c = stream.step()
```

A prospective update applies from the current last input position onward.
A retroactive update recomputes the entire observed history under the new
program. Previously emitted IDs remain fixed. Intervals are half open.
Channels, vector coefficients, rotations and reductions operate only along
the feature axis. The source instruction exposes the full aligned input of
a projection. Dotting that input with a vector, applying an arbitrary chain
of supported functions, multiplying by another vector and adding register
zero subsumes rank-one weight updates. Repeat for higher rank. The test suite
checks the linear case against a direct matrix expression.

The interpreter supports finite compositions of the instructions declared in
deep_reconfiguration.py. This covers arbitrary depth subject to available
memory, within the stated module and operator interface. There is no implicit
support for arbitrary Python callbacks, new architectures or a continuum
of real parameter settings. Torch arithmetic is floating point. Greedy
decisions round scores to the repository's integer grid and break ties by
lowest token ID. Bitwise checks refer to the recorded backend and settings.

## Shared execution and inversion

A forward pass captures each block's inputs, positional arguments and masks
under a fixed Atlas state. Branches share the reference up to their first
change. From there each distinct parent and local edit tuple runs once.
Equal local settings following different parents stay separate. No edited
state is carried across different token sequences. The experiment compares
all prefix logits of every candidate to an independent full pass before
scoring. The memory cost includes captured block inputs and one logits
tensor per distinct leaf. Search batches bound concurrent candidate count.

The inverse engine groups candidates by actual generated history at each
step, including after wildcard targets. It prunes mismatches and returns
all matches in the inspected prefix of the candidate stream. The guarded
solver visits finite Cartesian products by increasing total absolute tick
displacement. Each coordinate is sorted by distance to its origin. A cell's
unique parent decrements its last nonzero index, so edge costs never decrease.
The first feasible cell in this ordering has minimum cost. All constraints
must hold for the same settings. Every witness is replayed cold. An exhausted
domain gives infeasible. A budget cutoff with unvisited cells gives unknown.
Search can require the full product in the worst case. Search work counters
exclude the final independent cold witness.

The dynamic solver takes a finite list of tick dictionaries in choices.
It searches a tree of prospective schedules with a priority queue ordered by
cumulative absolute displacement from the supplied origin at each step.
All prompts have equal target lengths, with null for wildcard positions.
Each expansion appends one control to every surviving prompt and prunes
an entire subtree on a mismatch. Nonnegative edge costs make the first
complete schedule removed from the queue optimal. The budget counts expanded
prefixes. Cutoff reports a lower bound. The checkpoint examples also compare
the optimum with exhaustive live generation for all nine two-step schedules.

## Benchmark protocol

```sh
for phase in reference deep response
do
  python harness/measure_deep.py --model-dir "$MODELS" --dataset "$TEST_PARQUET" --phase "$phase" --output /tmp/recheck
done
python harness/report_deep.py --directory /tmp/recheck
python harness/report_deep.py --check
```

Sixteen midpoint-spaced WikiText-2 raw test passages of 900–1299 characters
are disjoint from the 1400+ character adaptation campaigns. Use the first
128 tokens without special tokens for each tokenizer. The fit ends at 40,
guard targets are 40–63, and scored targets are 64–127, all zero based.
Each model sees the same texts. Tokenizations differ across models.
Never rank models by directly comparing these per-token losses.

* Reference runs reuse the original eleven procedures, budgets and two-step
  gradient baselines. The added suffix cache uses up to five matching
  preceding tokens with recency weighting. The neural cache uses cosine
  similarity of final hidden states with scale 20. Both interpolate at a
  rate chosen on the guard.
* Deep search tests identity plus eight programs with nonlinear edits in
  every activation and two residual sites. Selection minimizes guard loss.
  Prefix replay is timed separately in alternating order by passage index
  parity. The deep method time includes shared search, selection and
  held-out evaluation. Cold audit work is separate.
* The predictive ablation uses a causal likelihood mixture over three
  temperatures, three repeat strengths and two suffix-copy rates. Repeat
  evidence comes from the accumulated squared surprisal of past occurrences.
  Weights for the next prediction depend only on earlier outcomes. Both
  deep and frozen variants use this same predictor.
* The response experiment was designed after observing the Pythia guard
  rejecting all eight initial programs. Its two signed edits rescale each
  activation by at most 4/256 relative to its magnitude and depend on the
  current channel mean. A causal posterior pools both branches with the
  original. The predictive variant factors the 18 expert distributions into
  three dense bases and sparse corrections on seen tokens. Tests compare
  it against the direct computation and check prefix causality.

Accuracy uses the largest probability, matching the prior benchmark. The
steering experiment separately uses integer decisions. Bootstrap intervals
resample paired passages 10,000 times with seed 33. The best comparator is
chosen by aggregate loss among the eleven reference methods and two added
caches. Intervals are exploratory, with no correction for selection or
multiple comparisons. All phases use one thread per process. They overlapped
on a shared CPU, so seconds are diagnostic. Budgets differ across methods.
The measurements cover these implementations, models and short passages.
They cannot establish superiority over all methods, tasks or hardware.
