# Exact behavior identification

Each probe returns the complete tagged behavior on one input. The target
is promised to be in the finite table. Lower worst-case probe count is better.
Uniform counts each source candidate once, including behavioral aliases.
The independently checked minimum depth applies to every prior.

| Family | Programs | Behaviors | Inputs | First | Balanced | Minimum | Mean at uniform optimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| [set](set-policy.json) | 9 | 7 | 24 | 3 | 2 | 2 | 1.778 |
| [list](list-policy.json) | 14 | 13 | 120 | 4 | 2 | 2 | 1.143 |
| [text](text-policy.json) | 18 | 16 | 156 | 6 | 3 | 2 | 1.889 |
| [predicate](predicate-policy.json) | 24 | 23 | 13 | 7 | 5 | 5 | 4.583 |
| [sequence](sequence-policy.json) | 16 | 15 | 120 | 8 | 4 | 4 | 3.875 |
| [interval](interval-policy.json) | 46 | 46 | 9 | 9 | 9 | 9 | 5.739 |

## Prior-weighted mean questions

Within each family, expectations use that row's integer model weights.
The table averages the six family expectations equally. Compare across
columns within a row only. Uniform tree uses a model-free optimal policy.
Heuristics are unconstrained and may exceed minimum depth. A lower
expected count at greater depth is a different tradeoff.

| Prior | Uniform tree | Gini | Top-two disagreement | Minimax then mean | Unrestricted mean optimum |
|---|---:|---:|---:|---:|---:|
| uniform | 3.1678 | 3.1622 | 4.3114 | 3.1678 | 3.1401 |
| pythia-70m/frozen | 3.7973 | 3.4467 | 4.1468 | 3.6709 | 3.2142 |
| pythia-70m/lora | 3.8047 | 3.3051 | 4.2983 | 3.6816 | 3.2032 |
| pythia-70m/deep | 3.8038 | 3.3197 | 4.3121 | 3.6877 | 3.2267 |
| pythia-70m/feedback | 3.8069 | 3.3152 | 4.2986 | 3.6904 | 3.2233 |
| pythia-70m/mixture | 3.8047 | 3.3154 | 4.3036 | 3.6866 | 3.2204 |
| SmolLM2-135M/frozen | 3.5841 | 3.5060 | 4.5900 | 3.5304 | 3.4290 |
| SmolLM2-135M/lora | 3.5722 | 3.4705 | 4.6523 | 3.5056 | 3.4200 |
| SmolLM2-135M/deep | 3.5652 | 3.4621 | 4.6504 | 3.4964 | 3.4133 |
| SmolLM2-135M/feedback | 3.5648 | 3.4612 | 4.6550 | 3.4957 | 3.4139 |
| SmolLM2-135M/mixture | 3.5665 | 3.4633 | 4.6562 | 3.4979 | 3.4156 |
| gpt2/frozen | 3.7131 | 3.5547 | 4.4811 | 3.6739 | 3.3677 |
| gpt2/lora | 3.6671 | 3.6024 | 4.6818 | 3.6259 | 3.4655 |
| gpt2/deep | 3.6646 | 3.6045 | 4.6936 | 3.6238 | 3.4602 |
| gpt2/feedback | 3.6782 | 3.6050 | 4.6590 | 3.6374 | 3.4670 |
| gpt2/mixture | 3.6699 | 3.6044 | 4.6756 | 3.6294 | 3.4619 |

This result concerns worst-case and prior-weighted query counts within
the stated model. It excludes precomputation, scoring, wall time and
the cost of the independent audit. See [scope](../../docs/BEHAVIOR.md).
