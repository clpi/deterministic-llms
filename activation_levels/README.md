# Activation levels experiment

Small CPU study of activation functions whose shape and level are set at run
time from a level coordinate.  See [REPORT.md](REPORT.md) for the results.

## Layout

- `model.py`: model, tasks, five parametric approaches, two baselines,
  training loop, deterministic evaluation, and the default-equivalence check.
- `run_experiments.py`: trains one (task, approach) twice with the same seed
  and writes `results/<task>__<approach>.json` (measurements + determinism).
- `measure_throughput.py`: single-process throughput per approach.
- `summarize.py`: builds the markdown tables in `results/summary.md`.
- `data/tiny_shakespeare.txt`: local copy of Karpathy's tiny Shakespeare
  (sha256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`).
- `results/`: JSON measurements, throughput, default equivalence, summary.

## Requirements

Python 3.12, numpy, and torch CPU (`torch==2.16.0+cpu` was used):

```sh
python3 -m venv .venv
.venv/bin/pip install numpy torch --index-url https://download.pytorch.org/whl/cpu
```

## Run

From `activation_levels/`:

```sh
# all approaches on both tasks, four processes at a time
for t in copy text; do
  for a in baseline_relu baseline_swiglu shared_spline_controller \
           basis_mixture swiglu_tau_gain per_neuron_lowrank_spline \
           level_coordinate; do echo "$t $a"; done
done | xargs -P 4 -n 2 bash -c \
  '.venv/bin/python run_experiments.py --task "$0" --approach "$1"'

.venv/bin/python measure_throughput.py
.venv/bin/python -c "import sys; sys.path.insert(0,'.'); import model as M; \
  import json; json.dump(M.check_default_equivalence(), \
  open('results/default_equivalence.json','w'), indent=2)"
.venv/bin/python summarize.py
```

One run of `run_experiments.py` trains twice with the same seed and records
whether parameter hashes, output hashes, loss curves, and per-level losses
are identical.  Everything runs on CPU with one thread per process, fixed
seeds, and `torch.use_deterministic_algorithms(True)`.

## Settings

- Copy task: 10 source tokens, 6-token source, separator, copy.  3600 steps,
  batch 32, sequence length 12, AdamW lr 3e-3, weight decay 0.01.  Loss is
  measured on target positions 5..11 (SEP and copied tokens); the first five
  targets are random source tokens and have an irreducible floor.
- Text task: tiny Shakespeare char level.  3600 steps, batch 16, window 32,
  AdamW lr 3e-3, weight decay 0.01.
- Level schedule: wider and per-level balanced.  Training cycles through 9
  levels `[-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]`, 400 steps each.
  Held-out levels are `[-2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25,
  1.75, 2.5]` (interpolation and outer extrapolation).
- Multi-seed check: `run_seeds.py --task text --approach <approach> --seed <n>`
  runs one seed and writes `results/seeds/<task>__<approach>__seed<n>.json`.
  Seeds 0-4 were run for `baseline_relu`, `baseline_swiglu`, and
  `level_coordinate`; see REPORT.md section 5b and `results/seeds_summary.json`.
- Model: 2 layers, d=32, 2 heads, d_ff=64, tied embeddings.
- Training levels: `[-1.0, -0.5, 0.0, 0.5, 1.0]`, cycled per step.
- Held-out levels: `[-0.75, -0.25, 0.25, 0.75, 1.5]` (interpolation and
  extrapolation).  Level 0 reproduces the standard baseline exactly.
