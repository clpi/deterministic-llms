# File-disjoint CPython comparison

Each model scores 48 files × 96 next-token predictions. Lower NLL is better.
Δ is transport minus the named row in nats/token. Negative favors transport.
The 95% percentile intervals resample paired files 20,000 times (seed 37).
They describe this panel, with no adjustment for multiple comparisons,
pretraining overlap, related files, different training seeds or model selection.
The final three rows disable paths after fitting transport. They are diagnostics.
See [protocol and limitations](../../docs/TRANSPORT.md).

## [pythia-70m](pythia-70m.json)

| Method | Trainable | LR / step | NLL | Correct / 4608 | Δ NLL [95%] |
|---|---:|---:|---:|---:|---:|
| frozen | 0 | — | 3.1286 | 2028 | -0.0325 [-0.0504, -0.0147] |
| warp | 36864 | 0.004 / 24 | 3.0713 | 2057 | +0.0249 [+0.0149, +0.0348] |
| lora | 61440 | 0.001 / 24 | 3.0581 | 2094 | +0.0380 [+0.0283, +0.0480] |
| local | 61440 | 0.004 / 24 | 3.0742 | 2061 | +0.0220 [+0.0141, +0.0299] |
| transport | 61440 | 0.004 / 24 | 3.0961 | 2058 | — |
| time | shared | shared | 3.0962 | 2058 | -0.0001 [-0.0005, +0.0003] |
| depth | shared | shared | 3.0944 | 2061 | +0.0018 [+0.0010, +0.0025] |
| disconnected | shared | shared | 3.0947 | 2060 | +0.0014 [+0.0010, +0.0019] |

The follow-up development selector picks **lora** (3.0879 development NLL).

Streaming lag adds 96 bytes per sequence. Chunking changed 0/32 greedy decisions. Maximum absolute logit difference was 0.01.
