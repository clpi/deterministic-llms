# Prediction with switching experts

Each checkpoint predicts 96 tokens per file following 256 warmup positions.
Lower mean negative log likelihood (NLL) is better. Intervals compare
each method to the previous mixture using paired file resampling
(20,000 draws, seed 37, 95% percentile). The panels share parameters.
See [method and scope](../../docs/BEHAVIOR.md).

The portfolio is a post-hoc follow-up on transfer only. Its posterior carries
across all files of a checkpoint. Its loss is reconstructed from sequence
likelihoods. No portfolio top-1 count can be inferred from these records.

## Disjoint transfer files

### [pythia-70m](pythia-70m-transfer.json)

| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |
|---|---:|---:|---:|
| frozen | 2.17667 | +0.03685 [+0.01663, +0.05766] | 1823 |
| lora | 2.19261 | +0.05278 [+0.03650, +0.07019] | 1805 |
| recency | 2.18839 | +0.04857 [+0.03481, +0.06315] | 1805 |
| neural | 2.18550 | +0.04568 [+0.03229, +0.05986] | 1805 |
| surface | 2.14752 | +0.00770 [+0.00380, +0.01170] | 1798 |
| deep | 2.13877 | -0.00105 [-0.00337, +0.00122] | 1796 |
| feedback | 2.13794 | -0.00188 [-0.00426, +0.00014] | 1801 |
| mixture | 2.13982 | — | 1800 |
| protected | 2.14473 | +0.00490 [+0.00136, +0.00921] | 1805 |
| interaction | 2.12942 | -0.01040 [-0.01761, -0.00362] | 1803 |
| switch | 2.13648 | -0.00335 [-0.00716, +0.00034] | 1799 |

Smallest slack across all path bounds was 0.06031 nats per file.

Portfolio NLL was 2.13020. Excess cumulative loss over the best fixed method was 2.39790 nats over 3,072 tokens.

[Live portfolio replay](pythia-70m-portfolio.json) on the first file got 72/96 right. Mean NLL was 1.1689902 live and 1.1689501 from the batched evidence.

### [SmolLM2-135M](SmolLM2-135M-transfer.json)

| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |
|---|---:|---:|---:|
| frozen | 1.56759 | -0.01430 [-0.02180, -0.00708] | 2092 |
| lora | 1.58892 | +0.00703 [+0.00146, +0.01313] | 2072 |
| recency | 1.58892 | +0.00703 [+0.00146, +0.01313] | 2072 |
| neural | 1.58524 | +0.00335 [-0.00312, +0.00969] | 2071 |
| surface | 1.58122 | -0.00067 [-0.00298, +0.00161] | 2068 |
| deep | 1.58222 | +0.00033 [-0.00086, +0.00161] | 2068 |
| feedback | 1.58377 | +0.00188 [+0.00035, +0.00357] | 2067 |
| mixture | 1.58189 | — | 2071 |
| protected | 1.58311 | +0.00122 [+0.00010, +0.00257] | 2072 |
| interaction | 1.58195 | +0.00006 [-0.00301, +0.00307] | 2067 |
| switch | 1.58055 | -0.00134 [-0.00368, +0.00074] | 2073 |

Smallest slack across all path bounds was 0.59595 nats per file.

Portfolio NLL was 1.56837. Excess cumulative loss over the best fixed method was 2.39790 nats over 3,072 tokens.

### [gpt2](gpt2-transfer.json)

| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |
|---|---:|---:|---:|
| frozen | 1.70800 | +0.24299 [+0.19775, +0.28881] | 2141 |
| lora | 1.48997 | +0.02496 [+0.01621, +0.03398] | 2260 |
| recency | 1.48713 | +0.02212 [+0.01465, +0.03012] | 2260 |
| neural | 1.48217 | +0.01717 [+0.00968, +0.02476] | 2260 |
| surface | 1.46685 | +0.00185 [-0.00140, +0.00547] | 2255 |
| deep | 1.46702 | +0.00201 [-0.00219, +0.00679] | 2258 |
| feedback | 1.46892 | +0.00391 [-0.00040, +0.00882] | 2256 |
| mixture | 1.46501 | — | 2259 |
| protected | 1.46645 | +0.00144 [-0.00060, +0.00364] | 2260 |
| interaction | 1.46494 | -0.00007 [-0.00681, +0.00718] | 2258 |
| switch | 1.46350 | -0.00151 [-0.00405, +0.00105] | 2258 |

Smallest slack across all path bounds was 0.35147 nats per file.

Portfolio NLL was 1.46427. Excess cumulative loss over the best fixed method was 2.37659 nats over 3,072 tokens.

## Original source files

### [pythia-70m](pythia-70m.json)

| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |
|---|---:|---:|---:|
| lora | 2.23814 | +0.04871 [+0.03185, +0.06590] | 1772 |
| recency | 2.23507 | +0.04563 [+0.03053, +0.06024] | 1772 |
| neural | 2.23235 | +0.04292 [+0.02830, +0.05716] | 1772 |
| surface | 2.19695 | +0.00751 [+0.00391, +0.01122] | 1769 |
| deep | 2.18901 | -0.00043 [-0.00266, +0.00191] | 1773 |
| feedback | 2.18873 | -0.00071 [-0.00220, +0.00077] | 1779 |
| mixture | 2.18944 | — | 1777 |
| protected | 2.19166 | +0.00223 [-0.00015, +0.00483] | 1772 |
| interaction | 2.18183 | -0.00761 [-0.01348, -0.00206] | 1770 |
| switch | 2.18668 | -0.00275 [-0.00711, +0.00111] | 1773 |

Smallest slack across all path bounds was 0.15731 nats per file.

Cached replay disagreed on 0/16 top choices. Maximum absolute target log probability difference was 0.0051289.

### [SmolLM2-135M](SmolLM2-135M.json)

| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |
|---|---:|---:|---:|
| lora | 1.72234 | +0.00727 [+0.00187, +0.01280] | 1987 |
| recency | 1.72234 | +0.00727 [+0.00187, +0.01280] | 1987 |
| neural | 1.71982 | +0.00475 [-0.00010, +0.01007] | 1987 |
| surface | 1.71575 | +0.00068 [-0.00180, +0.00318] | 1986 |
| deep | 1.71535 | +0.00028 [-0.00200, +0.00263] | 1984 |
| feedback | 1.71596 | +0.00089 [-0.00200, +0.00374] | 1984 |
| mixture | 1.71507 | — | 1985 |
| protected | 1.71545 | +0.00038 [-0.00078, +0.00153] | 1987 |
| interaction | 1.71496 | -0.00011 [-0.00355, +0.00337] | 1988 |
| switch | 1.71413 | -0.00094 [-0.00275, +0.00082] | 1988 |

Smallest slack across all path bounds was 1.35047 nats per file.

Cached replay disagreed on 0/16 top choices. Maximum absolute target log probability difference was 2.4121e-05.

### [gpt2](gpt2.json)

| Method | NLL | Δ vs mixture [95%] | Correct / 3072 |
|---|---:|---:|---:|
| lora | 1.71213 | +0.03307 [+0.02333, +0.04279] | 2141 |
| recency | 1.71084 | +0.03178 [+0.02252, +0.04147] | 2142 |
| neural | 1.70390 | +0.02485 [+0.01676, +0.03357] | 2143 |
| surface | 1.68409 | +0.00504 [+0.00066, +0.01064] | 2149 |
| deep | 1.68684 | +0.00778 [+0.00404, +0.01191] | 2153 |
| feedback | 1.68121 | +0.00216 [-0.00171, +0.00609] | 2140 |
| mixture | 1.67905 | — | 2147 |
| protected | 1.67983 | +0.00078 [-0.00084, +0.00259] | 2141 |
| interaction | 1.67877 | -0.00028 [-0.00674, +0.00593] | 2149 |
| switch | 1.67935 | +0.00030 [-0.00181, +0.00233] | 2147 |

Smallest slack across all path bounds was 0.11168 nats per file.

Cached replay disagreed on 0/16 top choices. Maximum absolute target log probability difference was 4.4103e-05.
