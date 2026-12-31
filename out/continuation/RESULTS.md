# One-pass continuation results

Each checkpoint predicts 96 tokens per file after 256 warmup positions. Lower negative
log likelihood (NLL) is better. Accuracy counts exact next-token matches. The main
comparison uses the joint readout throughout. The reference corpus supplies extra
information. The tuned cache and external readout use that same corpus.
See the [protocol and replay instructions](../../docs/CONTINUATIONS.md).

## Fresh panels

Differences are joint minus frozen. Brackets are paired 95% percentile intervals
from 20,000 file bootstrap draws with seed 71. Accuracy differences are percentage
points. These are descriptive intervals without multiple comparison correction.

| Library | Checkpoint | Joint NLL | Δ NLL [95%] | Joint correct / 3072 | Δ points [95%] |
|---|---|---:|---:|---:|---:|
| transformers | pythia-70m | 0.75426 | -1.2068 [-1.5046, -0.9207] | 2595 | +20.9635 [+15.6250, +26.5951] |
| transformers | SmolLM2-135M | 0.66969 | -0.7802 [-1.0195, -0.5543] | 2616 | +16.1458 [+11.1979, +21.2240] |
| transformers | gpt2 | 0.59074 | -1.2963 [-1.5692, -1.0486] | 2695 | +20.9310 [+16.5365, +25.6836] |
| sympy | pythia-70m | 1.88106 | -0.1881 [-0.2780, -0.1124] | 1894 | +2.1484 [+0.5534, +3.9714] |
| sympy | SmolLM2-135M | 1.50053 | -0.0539 [-0.1204, -0.0081] | 2051 | +1.4648 [+0.2930, +2.9948] |
| sympy | gpt2 | 1.15925 | -0.4069 [-0.5474, -0.2896] | 2313 | +6.3151 [+4.1341, +8.8542] |

## Comparison with the strongest previous controls

Choose the lowest mean loss and the largest number correct separately among
eleven controls on each panel. The winners need not coincide. The intervals
below compare to the selected accuracy winner, without adjusting for selection.
Perplexity reduction is 1 − exp(joint NLL − lowest previous NLL).

| Library | Checkpoint | Perplexity reduction | Previous best correct | Joint gain | Δ points [95%] |
|---|---|---:|---:|---:|---:|
| transformers | pythia-70m | 68.05% | 1964 (switch) | +631 | +20.5404 [+15.0065, +26.3346] |
| transformers | SmolLM2-135M | 54.17% | 2120 (frozen) | +496 | +16.1458 [+11.1979, +21.2240] |
| transformers | gpt2 | 63.57% | 2172 (mixture) | +523 | +17.0247 [+12.3047, +22.0703] |
| sympy | pythia-70m | 14.05% | 1828 (frozen) | +66 | +2.1484 [+0.5534, +3.9714] |
| sympy | SmolLM2-135M | 5.25% | 2006 (frozen) | +45 | +1.4648 [+0.2930, +2.9948] |
| sympy | gpt2 | 14.39% | 2269 (switch) | +44 | +1.4323 [-0.3581, +3.7109] |

Counts summed across model-specific tokenizations give a descriptive total
over 18,432 predictions. The same source files recur across checkpoints.

| Method | Correct | Accuracy |
|---|---:|---:|
| prior | 12,359 | 67.05% |
| frozen | 12,076 | 65.52% |
| cache | 13,333 | 72.34% |
| joint | 14,164 | 76.84% |
| external | 14,174 | 76.90% |
| hedge | 14,162 | 76.83% |

## Available matching context

Positions are grouped by the longest preceding token suffix found in reference
memory with a successor. Grouping does not use the next token. Cells show NLL
and accuracy. Long matches can reflect shared templates or copied code.

| Library | Checkpoint | Match length | Tokens | Frozen | Cache | External | Joint |
|---|---|---:|---:|---:|---:|---:|---:|
| transformers | [pythia-70m](pythia-70m-transformers-contexts.json) | 0–3 | 728 | 1.7862 / 67.2% | 1.7368 / 69.1% | 1.5832 / 69.4% | 1.5634 / 69.1% |
| transformers | [pythia-70m](pythia-70m-transformers-contexts.json) | 4–11 | 706 | 1.8163 / 66.3% | 1.2952 / 72.2% | 1.1071 / 76.1% | 1.0966 / 75.8% |
| transformers | [pythia-70m](pythia-70m-transformers-contexts.json) | 12+ | 1638 | 2.1012 / 60.7% | 0.7982 / 79.7% | 0.2476 / 95.1% | 0.2471 / 95.1% |
| transformers | [SmolLM2-135M](SmolLM2-135M-transformers-contexts.json) | 0–3 | 793 | 1.5789 / 67.1% | 1.5647 / 67.6% | 1.4889 / 68.5% | 1.4896 / 68.5% |
| transformers | [SmolLM2-135M](SmolLM2-135M-transformers-contexts.json) | 4–11 | 596 | 1.3200 / 72.3% | 1.0660 / 75.0% | 0.9006 / 78.7% | 0.8984 / 78.7% |
| transformers | [SmolLM2-135M](SmolLM2-135M-transformers-contexts.json) | 12+ | 1683 | 1.4352 / 68.7% | 0.7923 / 76.6% | 0.2027 / 95.4% | 0.2024 / 95.3% |
| transformers | [gpt2](gpt2-transformers-contexts.json) | 0–3 | 420 | 2.2700 / 58.3% | 2.0710 / 59.0% | 1.8138 / 64.0% | 1.8176 / 63.8% |
| transformers | [gpt2](gpt2-transformers-contexts.json) | 4–11 | 512 | 1.6983 / 71.1% | 0.9265 / 80.7% | 0.8342 / 81.8% | 0.8398 / 81.8% |
| transformers | [gpt2](gpt2-transformers-contexts.json) | 12+ | 2140 | 1.8571 / 67.4% | 0.4860 / 92.7% | 0.2918 / 93.7% | 0.2904 / 93.8% |
| sympy | [pythia-70m](pythia-70m-sympy-contexts.json) | 0–3 | 2131 | 2.1127 / 59.2% | 2.1585 / 59.4% | 2.0304 / 58.9% | 2.0232 / 59.1% |
| sympy | [pythia-70m](pythia-70m-sympy-contexts.json) | 4–11 | 844 | 1.9049 / 61.5% | 1.7351 / 64.0% | 1.6251 / 65.9% | 1.6209 / 65.5% |
| sympy | [pythia-70m](pythia-70m-sympy-contexts.json) | 12+ | 97 | 2.5396 / 48.5% | 1.4905 / 66.0% | 1.0274 / 84.5% | 1.0228 / 84.5% |
| sympy | [SmolLM2-135M](SmolLM2-135M-sympy-contexts.json) | 0–3 | 2296 | 1.6013 / 64.7% | 1.6467 / 64.7% | 1.5959 / 64.7% | 1.5952 / 64.7% |
| sympy | [SmolLM2-135M](SmolLM2-135M-sympy-contexts.json) | 4–11 | 702 | 1.3731 / 67.4% | 1.3161 / 68.8% | 1.2536 / 71.8% | 1.2521 / 71.7% |
| sympy | [SmolLM2-135M](SmolLM2-135M-sympy-contexts.json) | 12+ | 74 | 1.8213 / 63.5% | 1.3704 / 68.9% | 0.9116 / 85.1% | 0.9199 / 85.1% |
| sympy | [gpt2](gpt2-sympy-contexts.json) | 0–3 | 1312 | 1.8216 / 63.5% | 1.9232 / 62.7% | 1.5313 / 68.4% | 1.5254 / 68.3% |
| sympy | [gpt2](gpt2-sympy-contexts.json) | 4–11 | 1092 | 1.3078 / 74.4% | 1.0277 / 77.7% | 0.8912 / 80.7% | 0.8848 / 80.5% |
| sympy | [gpt2](gpt2-sympy-contexts.json) | 12+ | 668 | 1.4869 / 71.0% | 1.0182 / 80.2% | 0.8812 / 80.7% | 0.8886 / 80.5% |

## Fresh Transformers modules

Each pair is mean NLL and correct predictions out of 3,072. The frozen
guard preserves the original model's decisions. The LoRA guard preserves
the adapter's decisions.

| Method | [pythia-70m](pythia-70m-transformers.json) | [SmolLM2-135M](SmolLM2-135M-transformers.json) | [gpt2](gpt2-transformers.json) |
|---|---:|---:|---:|
| frozen | 1.96110 / 1951 | 1.44992 / 2120 | 1.88707 / 2052 |
| cache | 1.13487 / 2318 | 1.04476 / 2273 | 0.77609 / 2645 |
| local | 1.73448 / 1959 | 1.36530 / 2130 | 1.47092 / 2154 |
| external | 0.76166 / 2599 | 0.67014 / 2618 | 0.59026 / 2694 |
| joint | 0.75426 / 2595 | 0.66969 / 2616 | 0.59074 / 2695 |
| hedge | 0.75946 / 2595 | 0.67293 / 2617 | 0.59485 / 2691 |
| frozen guard | 1.10995 / 1951 | 0.88306 / 2120 | 0.89540 / 2052 |
| lora | 1.97006 / 1952 | 1.48128 / 2098 | 1.65112 / 2165 |
| surface | 1.91420 / 1953 | 1.46758 / 2109 | 1.61608 / 2165 |
| deep | 1.90962 / 1949 | 1.46811 / 2111 | 1.61765 / 2157 |
| feedback | 1.90989 / 1958 | 1.46996 / 2110 | 1.61154 / 2168 |
| mixture | 1.91028 / 1962 | 1.46790 / 2118 | 1.61311 / 2172 |
| LoRA guard | 1.91378 / 1952 | 1.46882 / 2098 | 1.61287 / 2165 |
| neural | 1.95583 / 1952 | 1.47523 / 2098 | 1.64004 / 2164 |
| recency | 1.96001 / 1952 | 1.48128 / 2098 | 1.64705 / 2165 |
| interaction | 1.89539 / 1955 | 1.46754 / 2107 | 1.60059 / 2170 |
| switch | 1.90439 / 1964 | 1.46797 / 2112 | 1.60994 / 2171 |

### Paired NLL differences

The strongest prior method is the lowest mean loss among frozen inference
and the ten previous adapted predictors on this panel. This comparison
favors those controls by selecting them after scoring.

| Checkpoint | Prior method | Joint − prior | Joint − cache | Joint − external |
|---|---|---:|---:|---:|
| pythia-70m | interaction | -1.1411 [-1.4420, -0.8505] | -0.3806 [-0.4556, -0.3087] | -0.0074 [-0.0115, -0.0035] |
| SmolLM2-135M | frozen | -0.7802 [-1.0195, -0.5543] | -0.3751 [-0.4767, -0.2775] | -0.0005 [-0.0020, +0.0010] |
| gpt2 | interaction | -1.0099 [-1.2962, -0.7533] | -0.1854 [-0.2140, -0.1570] | +0.0005 [-0.0023, +0.0034] |

## Fresh SymPy modules

Each pair is mean NLL and correct predictions out of 3,072. The frozen
guard preserves the original model's decisions. The LoRA guard preserves
the adapter's decisions.

| Method | [pythia-70m](pythia-70m-sympy.json) | [SmolLM2-135M](SmolLM2-135M-sympy.json) | [gpt2](gpt2-sympy.json) |
|---|---:|---:|---:|
| frozen | 2.06912 / 1828 | 1.55441 / 2006 | 1.56618 / 2119 |
| cache | 2.02106 / 1869 | 1.56449 / 2020 | 1.40808 / 2208 |
| local | 2.01009 / 1827 | 1.55122 / 2000 | 1.33214 / 2258 |
| external | 1.88738 / 1893 | 1.50118 / 2053 | 1.16238 / 2317 |
| joint | 1.88106 / 1894 | 1.50053 / 2051 | 1.15925 / 2313 |
| hedge | 1.87814 / 1896 | 1.49562 / 2046 | 1.16368 / 2317 |
| frozen guard | 1.92082 / 1828 | 1.51148 / 2006 | 1.21793 / 2119 |
| lora | 2.07634 / 1797 | 1.56892 / 1996 | 1.34449 / 2264 |
| surface | 2.04214 / 1825 | 1.56607 / 1983 | 1.32427 / 2253 |
| deep | 2.03577 / 1824 | 1.56700 / 1993 | 1.32655 / 2248 |
| feedback | 2.03935 / 1818 | 1.56820 / 1992 | 1.31974 / 2261 |
| mixture | 2.03581 / 1814 | 1.56527 / 1987 | 1.31604 / 2264 |
| LoRA guard | 2.03882 / 1797 | 1.56489 / 1996 | 1.31748 / 2264 |
| neural | 2.06999 / 1797 | 1.56864 / 1995 | 1.34032 / 2264 |
| recency | 2.07263 / 1797 | 1.56892 / 1996 | 1.34629 / 2263 |
| interaction | 2.03411 / 1812 | 1.56647 / 1994 | 1.31736 / 2258 |
| switch | 2.03245 / 1819 | 1.56368 / 1992 | 1.31458 / 2269 |

### Paired NLL differences

The strongest prior method is the lowest mean loss among frozen inference
and the ten previous adapted predictors on this panel. This comparison
favors those controls by selecting them after scoring.

| Checkpoint | Prior method | Joint − prior | Joint − cache | Joint − external |
|---|---|---:|---:|---:|
| pythia-70m | switch | -0.1514 [-0.2450, -0.0737] | -0.1400 [-0.1667, -0.1157] | -0.0063 [-0.0103, -0.0026] |
| SmolLM2-135M | frozen | -0.0539 [-0.1204, -0.0081] | -0.0640 [-0.0947, -0.0423] | -0.0006 [-0.0029, +0.0014] |
| gpt2 | switch | -0.1553 [-0.2749, -0.0680] | -0.2488 [-0.2841, -0.2128] | -0.0031 [-0.0071, +0.0009] |

## Previously examined Transformers modules

Each pair is mean NLL and correct predictions out of 3,072. The frozen
guard preserves the original model's decisions. The LoRA guard preserves
the adapter's decisions.

| Method | [pythia-70m](pythia-70m-legacy.json) | [SmolLM2-135M](SmolLM2-135M-legacy.json) | [gpt2](gpt2-legacy.json) |
|---|---:|---:|---:|
| frozen | 2.17668 / 1823 | 1.56760 / 2092 | 1.70800 / 2141 |
| cache | 1.23901 / 2225 | 1.09348 / 2211 | 0.73185 / 2662 |
| local | 1.93674 / 1814 | 1.47743 / 2088 | 1.33158 / 2253 |
| external | 0.83160 / 2534 | 0.70550 / 2610 | 0.57659 / 2714 |
| joint | 0.82911 / 2527 | 0.70481 / 2613 | 0.57684 / 2711 |
| hedge | 0.83291 / 2528 | 0.70509 / 2609 | 0.58106 / 2708 |
| frozen guard | 1.22577 / 1823 | 0.91140 / 2092 | 0.84022 / 2141 |
| lora | 2.19261 / 1805 | 1.58892 / 2072 | 1.48997 / 2260 |
| surface | 2.14752 / 1798 | 1.58122 / 2068 | 1.46685 / 2255 |
| deep | 2.13877 / 1796 | 1.58222 / 2068 | 1.46702 / 2258 |
| feedback | 2.13794 / 1801 | 1.58377 / 2067 | 1.46892 / 2256 |
| mixture | 2.13982 / 1800 | 1.58189 / 2071 | 1.46501 / 2259 |
| LoRA guard | 2.14473 / 1805 | 1.58311 / 2072 | 1.46645 / 2260 |
| recency | 2.18839 / 1805 | 1.58892 / 2072 | 1.48713 / 2260 |
| neural | 2.18550 / 1805 | 1.58524 / 2071 | 1.48217 / 2260 |
| interaction | 2.12942 / 1803 | 1.58195 / 2067 | 1.46494 / 2258 |
| switch | 2.13648 / 1799 | 1.58055 / 2073 | 1.46350 / 2258 |

### Paired NLL differences

The strongest prior method is the lowest mean loss among frozen inference
and the ten previous adapted predictors on this panel. This comparison
favors those controls by selecting them after scoring.

| Checkpoint | Prior method | Joint − prior | Joint − cache | Joint − external |
|---|---|---:|---:|---:|
| pythia-70m | interaction | -1.3003 [-1.6975, -0.9305] | -0.4099 [-0.5283, -0.2985] | -0.0025 [-0.0050, -0.0000] |
| SmolLM2-135M | frozen | -0.8628 [-1.1230, -0.6101] | -0.3887 [-0.5066, -0.2748] | -0.0007 [-0.0021, +0.0009] |
| gpt2 | switch | -0.8867 [-1.1165, -0.6619] | -0.1550 [-0.1792, -0.1305] | +0.0002 [-0.0025, +0.0030] |

## WikiText-2 raw article windows

The memory index uses the training split. Python fit transfers coefficients
unchanged. The other learned methods fit 24 validation windows, then predict 96
tokens in each of 24 separate test articles. Cells show NLL and correct out
of 2,304. This subset differs from standard full-corpus perplexity.

| Method | [pythia-70m](pythia-70m-wiki.json) | [SmolLM2-135M](SmolLM2-135M-wiki.json) | [gpt2](gpt2-wiki.json) |
|---|---:|---:|---:|
| frozen | 3.80814 / 844 | 2.70535 / 1125 | 3.20353 / 987 |
| python_fit | 3.54436 / 884 | 2.61677 / 1132 | 3.05481 / 997 |
| cache | 3.65256 / 867 | 2.64103 / 1128 | 3.11353 / 1007 |
| local | 3.65856 / 846 | 2.66548 / 1131 | 3.12594 / 1000 |
| external | 3.51545 / 885 | 2.60697 / 1128 | 3.03020 / 1020 |
| joint | 3.50057 / 876 | 2.59992 / 1135 | 3.02381 / 1015 |
| hedge | 3.50587 / 881 | 2.59633 / 1136 | 3.02504 / 1018 |
| protected | 3.55340 / 844 | 2.60680 / 1125 | 3.05070 / 987 |

### Paired article differences

Joint minus each control, with 20,000 paired article bootstrap draws
using seed 72. Lower loss and higher accuracy favor joint. Intervals
cover variation across sampled articles, conditional on the fitted models.

| Checkpoint | Control | Δ NLL [95%] | Δ points [95%] |
|---|---|---:|---:|
| pythia-70m | frozen | -0.3076 [-0.4096, -0.2109] | +1.3889 [-0.0868, +2.7778] |
| pythia-70m | cache | -0.1520 [-0.1832, -0.1229] | +0.3906 [-0.6076, +1.3889] |
| pythia-70m | external | -0.0149 [-0.0220, -0.0078] | -0.3906 [-0.9115, +0.1302] |
| pythia-70m | python_fit | -0.0438 [-0.0654, -0.0239] | -0.3472 [-1.3889, +0.7378] |
| SmolLM2-135M | frozen | -0.1054 [-0.1613, -0.0539] | +0.4340 [-0.3906, +1.3021] |
| SmolLM2-135M | cache | -0.0411 [-0.0586, -0.0248] | +0.3038 [-0.5208, +1.1719] |
| SmolLM2-135M | external | -0.0071 [-0.0121, -0.0023] | +0.3038 [-0.1736, +0.8247] |
| SmolLM2-135M | python_fit | -0.0169 [-0.0302, -0.0027] | +0.1302 [-0.3472, +0.6076] |
| gpt2 | frozen | -0.1797 [-0.2502, -0.1128] | +1.2153 [-0.1302, +2.6476] |
| gpt2 | cache | -0.0897 [-0.1148, -0.0667] | +0.3472 [-0.7378, +1.4757] |
| gpt2 | external | -0.0064 [-0.0119, -0.0014] | -0.2170 [-0.6510, +0.2170] |
| gpt2 | python_fit | -0.0310 [-0.0422, -0.0199] | +0.7812 [-0.1302, +1.7361] |

## Live CPU replay

One prompt per model, 257 input tokens and 15 teacher-forced updates. Median
milliseconds over three rotations after warmup, excluding setup. The wall
clock includes contention. The process columns measure CPU time. Call counts
include three prefill chunks per pass. Portfolio uses separate adapted and
frozen caches. These timings do not establish throughput at scale.

| Model | Mode | Calls | Prefill wall | Prefill CPU | Step wall | Step CPU |
|---|---|---:|---:|---:|---:|---:|
| [pythia-70m](pythia-70m-live.json) | frozen | 18 | 897.83 | 894.39 | 103.29 | 101.73 |
| [pythia-70m](pythia-70m-live.json) | joint | 18 | 926.89 | 920.47 | 132.11 | 130.94 |
| [pythia-70m](pythia-70m-live.json) | portfolio | 36 | 17048.81 | 16881.49 | 250.85 | 248.95 |
| [SmolLM2-135M](SmolLM2-135M-live.json) | frozen | 18 | 4832.81 | 4816.43 | 344.09 | 330.74 |
| [SmolLM2-135M](SmolLM2-135M-live.json) | joint | 18 | 4879.39 | 4877.52 | 160.78 | 160.12 |
| [SmolLM2-135M](SmolLM2-135M-live.json) | portfolio | 36 | 23090.46 | 22683.24 | 834.60 | 812.16 |
| [gpt2](gpt2-live.json) | frozen | 18 | 7598.66 | 7295.72 | 158.21 | 157.53 |
| [gpt2](gpt2-live.json) | joint | 18 | 7192.41 | 6459.04 | 242.98 | 224.02 |
| [gpt2](gpt2-live.json) | portfolio | 36 | 34895.94 | 33803.15 | 814.75 | 768.07 |

| Model | Index payload MiB | Build seconds | Top-1 differences / 16 | Maximum log-probability error |
|---|---:|---:|---:|---:|
| pythia-70m | 9.25 | 24.74 | 0 | 0.000830751 |
| SmolLM2-135M | 8.61 | 14.78 | 0 | 4.18644e-06 |
| gpt2 | 14.49 | 26.89 | 0 | 8.89533e-05 |
