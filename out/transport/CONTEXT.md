# Source completion with a shared 256-token warmup

Each model scores 96 next tokens in each of 32 Transformers source files.
Each row uses the same LoRA weights and the same visible tokens. Lower NLL is better.
Δ is row minus LoRA. Brackets show a paired 95% percentile interval over files
(20,000 draws, seed 37). Related implementations can share code. The intervals
do not include training variation, pretraining overlap or multiple comparisons.
See [protocol](../../docs/PREFIX_FIELD.md).

## [pythia-70m](pythia-70m-context.json)

| Method | NLL | Δ [95%] | Correct / 3072 | Changed vs LoRA |
|---|---:|---:|---:|---:|
| lora | 2.2381 | — | 1772 | 0 |
| recency | 2.2351 | -0.0031 [-0.0084, +0.0015] | 1772 | 0 |
| neural | 2.2324 | -0.0058 [-0.0118, -0.0006] | 1772 | 0 |
| surface | 2.1969 | -0.0412 [-0.0581, -0.0246] | 1769 | 210 |
| deep | 2.1890 | -0.0491 [-0.0668, -0.0316] | 1773 | 250 |
| feedback | 2.1887 | -0.0494 [-0.0671, -0.0323] | 1779 | 272 |
| mixture | 2.1894 | -0.0487 [-0.0659, -0.0319] | 1777 | 255 |
| protected | 2.1917 | -0.0465 [-0.0632, -0.0303] | 1772 | 0 |

Post-hoc correct counts by previous occurrence of the target

| Previous occurrence | Targets | LoRA | Feedback | Mixture |
|---|---:|---:|---:|---:|
| Last 96 positions | 1973 | 1501 | 1514 | 1513 |
| Earlier only | 339 | 149 | 147 | 146 |
| Unseen in window | 760 | 122 | 118 | 118 |

Cached mixture replay changed 0/16 decisions. Maximum target log-probability difference was 0.005207.

## [SmolLM2-135M](SmolLM2-135M-context.json)

| Method | NLL | Δ [95%] | Correct / 3072 | Changed vs LoRA |
|---|---:|---:|---:|---:|
| lora | 1.7223 | — | 1987 | 0 |
| recency | 1.7223 | +0.0000 [+0.0000, +0.0000] | 1987 | 0 |
| neural | 1.7198 | -0.0025 [-0.0069, +0.0012] | 1987 | 3 |
| surface | 1.7157 | -0.0066 [-0.0117, -0.0016] | 1986 | 113 |
| deep | 1.7154 | -0.0070 [-0.0133, -0.0007] | 1984 | 135 |
| feedback | 1.7160 | -0.0064 [-0.0133, +0.0004] | 1984 | 136 |
| mixture | 1.7151 | -0.0073 [-0.0128, -0.0019] | 1985 | 107 |
| protected | 1.7154 | -0.0069 [-0.0120, -0.0018] | 1987 | 0 |

Post-hoc correct counts by previous occurrence of the target

| Previous occurrence | Targets | LoRA | Feedback | Mixture |
|---|---:|---:|---:|---:|
| Last 96 positions | 1896 | 1544 | 1548 | 1546 |
| Earlier only | 356 | 225 | 221 | 223 |
| Unseen in window | 820 | 218 | 215 | 216 |

Cached mixture replay changed 0/16 decisions. Maximum target log-probability difference was 2.416e-05.

## [gpt2](gpt2-context.json)

| Method | NLL | Δ [95%] | Correct / 3072 | Changed vs LoRA |
|---|---:|---:|---:|---:|
| lora | 1.7121 | — | 2141 | 0 |
| recency | 1.7108 | -0.0013 [-0.0051, +0.0021] | 2142 | 2 |
| neural | 1.7039 | -0.0082 [-0.0131, -0.0036] | 2143 | 3 |
| surface | 1.6841 | -0.0280 [-0.0361, -0.0196] | 2149 | 90 |
| deep | 1.6868 | -0.0253 [-0.0347, -0.0156] | 2153 | 123 |
| feedback | 1.6812 | -0.0309 [-0.0434, -0.0186] | 2140 | 150 |
| mixture | 1.6791 | -0.0331 [-0.0428, -0.0233] | 2147 | 108 |
| protected | 1.6798 | -0.0323 [-0.0419, -0.0228] | 2141 | 0 |

Post-hoc correct counts by previous occurrence of the target

| Previous occurrence | Targets | LoRA | Feedback | Mixture |
|---|---:|---:|---:|---:|
| Last 96 positions | 2320 | 1972 | 1967 | 1973 |
| Earlier only | 212 | 103 | 103 | 104 |
| Unseen in window | 540 | 66 | 70 | 70 |

Cached mixture replay changed 0/16 decisions. Maximum target log-probability difference was 4.437e-05.
