# Package transfer on three frozen checkpoints

Each checkpoint scores 48 files × 96 predictions. The last column counts changes
in top-1 token identity relative to LoRA. Lower NLL is better. Δ is row minus LoRA
in nats/token, with a paired 95% percentile interval resampling whole packages
(15 groups, 20,000 draws, seed 37). These descriptive intervals do not
cover training variability, pretraining overlap or multiple comparisons.
See [methods and caveats](../../docs/PREFIX_FIELD.md).

## [pythia-70m](pythia-70m-prefix.json)

| Method | NLL | Δ [95%] | Correct / 4608 | Changed |
|---|---:|---:|---:|---:|
| frozen | 2.8828 | +0.0764 [+0.0627, +0.0912] | 2126 | — |
| lora | 2.8064 | — | 2164 | 0 |
| recency | 2.8064 | +0.0000 [+0.0000, +0.0000] | 2164 | 0 |
| neural | 2.8064 | +0.0000 [+0.0000, +0.0000] | 2164 | 0 |
| surface | 2.7939 | -0.0124 [-0.0171, -0.0071] | 2163 | 209 |
| deep | 2.7940 | -0.0123 [-0.0182, -0.0056] | 2156 | 226 |
| mixture | 2.7939 | -0.0125 [-0.0171, -0.0071] | 2164 | 176 |
| protected | 2.7947 | -0.0116 [-0.0160, -0.0066] | 2164 | 0 |

The selected recency cache weight was 0.0.
The selected neural cache weight was 0.0.

Cached mixture replay changed 0/16 decisions with a maximum target log-probability difference of 0.0004733.
Cached protected replay changed 0/16 decisions with a maximum target log-probability difference of 0.0004733.

## [SmolLM2-135M](SmolLM2-135M-prefix.json)

| Method | NLL | Δ [95%] | Correct / 4608 | Changed |
|---|---:|---:|---:|---:|
| frozen | 2.4544 | +0.0603 [+0.0451, +0.0748] | 2364 | — |
| lora | 2.3941 | — | 2385 | 0 |
| recency | 2.3941 | +0.0000 [+0.0000, +0.0000] | 2385 | 0 |
| neural | 2.3941 | +0.0000 [+0.0000, +0.0000] | 2385 | 0 |
| surface | 2.3942 | +0.0002 [-0.0020, +0.0047] | 2390 | 175 |
| deep | 2.3945 | +0.0005 [-0.0016, +0.0041] | 2389 | 197 |
| mixture | 2.3930 | -0.0010 [-0.0025, +0.0015] | 2396 | 139 |
| protected | 2.3932 | -0.0008 [-0.0022, +0.0014] | 2385 | 0 |

The selected recency cache weight was 0.0.
The selected neural cache weight was 0.0.

Cached mixture replay changed 0/16 decisions with a maximum target log-probability difference of 1.853e-05.
Cached protected replay changed 0/16 decisions with a maximum target log-probability difference of 1.853e-05.

## [gpt2](gpt2-prefix.json)

| Method | NLL | Δ [95%] | Correct / 4608 | Changed |
|---|---:|---:|---:|---:|
| frozen | 2.8538 | +0.7911 [+0.7119, +0.8335] | 2527 | — |
| lora | 2.0627 | — | 2914 | 0 |
| recency | 2.0627 | +0.0000 [+0.0000, +0.0000] | 2914 | 0 |
| neural | 2.0645 | +0.0018 [-0.0002, +0.0036] | 2913 | 4 |
| surface | 2.0516 | -0.0111 [-0.0148, -0.0067] | 2922 | 114 |
| deep | 2.0518 | -0.0110 [-0.0147, -0.0072] | 2920 | 141 |
| mixture | 2.0520 | -0.0107 [-0.0139, -0.0073] | 2919 | 101 |
| protected | 2.0520 | -0.0107 [-0.0138, -0.0075] | 2914 | 0 |

The selected recency cache weight was 0.0.
The selected neural cache weight was 0.01.

Cached mixture replay changed 0/16 decisions with a maximum target log-probability difference of 5.928e-05.
Cached protected replay changed 0/16 decisions with a maximum target log-probability difference of 5.928e-05.
