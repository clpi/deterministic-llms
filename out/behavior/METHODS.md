# Method holes without behavioral answers

One site per source file, 32 SymPy and 32 NetworkX. All methods rank
a fixed vocabulary of standalone single-token names. The raw rows are
unconstrained within that vocabulary. Other rows use receiver type
or additional call metadata. Combined adds half the log of one plus
the CPython training count for that shape. Macro recall weights each
of 11 observed names equally. See [protocol](../../docs/BEHAVIOR.md).

| Scorer | Evidence | SymPy | NetworkX | Correct / 64 | Macro recall | Invalid shape |
|---|---|---:|---:|---:|---:|---:|
| pythia-70m/frozen | raw | 26 | 12 | 38 | 27.4% | 23 |
| pythia-70m/frozen | receiver | 28 | 22 | 50 | 38.8% | 9 |
| pythia-70m/frozen | shape | 30 | 27 | 57 | 71.4% | 0 |
| pythia-70m/frozen | combined | 30 | 28 | 58 | 74.4% | 0 |
| no model | prior | 30 | 28 | 58 | 67.4% | 0 |
| pythia-70m/lora | raw | 24 | 14 | 38 | 29.2% | 23 |
| pythia-70m/lora | receiver | 28 | 23 | 51 | 44.1% | 8 |
| pythia-70m/lora | shape | 30 | 26 | 56 | 64.6% | 0 |
| pythia-70m/lora | combined | 29 | 29 | 58 | 70.2% | 0 |
| pythia-70m/feedback | raw | 24 | 13 | 37 | 28.9% | 23 |
| pythia-70m/feedback | receiver | 28 | 22 | 50 | 43.9% | 8 |
| pythia-70m/feedback | shape | 30 | 25 | 55 | 64.3% | 0 |
| pythia-70m/feedback | combined | 29 | 29 | 58 | 70.2% | 0 |
| pythia-70m/mixture | raw | 24 | 13 | 37 | 28.9% | 23 |
| pythia-70m/mixture | receiver | 28 | 22 | 50 | 43.9% | 8 |
| pythia-70m/mixture | shape | 30 | 25 | 55 | 64.3% | 0 |
| pythia-70m/mixture | combined | 29 | 29 | 58 | 70.2% | 0 |
| SmolLM2-135M/frozen | raw | 29 | 22 | 51 | 53.0% | 8 |
| SmolLM2-135M/frozen | receiver | 29 | 27 | 56 | 58.3% | 2 |
| SmolLM2-135M/frozen | shape | 30 | 28 | 58 | 76.5% | 0 |
| SmolLM2-135M/frozen | combined | 30 | 29 | 59 | 77.3% | 0 |
| SmolLM2-135M/lora | raw | 29 | 23 | 52 | 55.3% | 7 |
| SmolLM2-135M/lora | receiver | 29 | 28 | 57 | 59.1% | 2 |
| SmolLM2-135M/lora | shape | 30 | 29 | 59 | 77.3% | 0 |
| SmolLM2-135M/lora | combined | 30 | 29 | 59 | 77.3% | 0 |
| SmolLM2-135M/feedback | raw | 29 | 23 | 52 | 55.3% | 7 |
| SmolLM2-135M/feedback | receiver | 29 | 28 | 57 | 59.1% | 2 |
| SmolLM2-135M/feedback | shape | 30 | 29 | 59 | 77.3% | 0 |
| SmolLM2-135M/feedback | combined | 30 | 29 | 59 | 77.3% | 0 |
| SmolLM2-135M/mixture | raw | 29 | 23 | 52 | 55.3% | 7 |
| SmolLM2-135M/mixture | receiver | 29 | 28 | 57 | 59.1% | 2 |
| SmolLM2-135M/mixture | shape | 30 | 29 | 59 | 77.3% | 0 |
| SmolLM2-135M/mixture | combined | 30 | 29 | 59 | 77.3% | 0 |
| gpt2/frozen | raw | 22 | 10 | 32 | 20.0% | 29 |
| gpt2/frozen | receiver | 27 | 18 | 45 | 41.9% | 13 |
| gpt2/frozen | shape | 29 | 24 | 53 | 65.4% | 0 |
| gpt2/frozen | combined | 30 | 29 | 59 | 70.5% | 0 |
| gpt2/lora | raw | 23 | 12 | 35 | 23.7% | 25 |
| gpt2/lora | receiver | 26 | 22 | 48 | 41.1% | 9 |
| gpt2/lora | shape | 29 | 23 | 52 | 60.1% | 0 |
| gpt2/lora | combined | 29 | 28 | 57 | 65.9% | 0 |
| gpt2/feedback | raw | 23 | 12 | 35 | 23.7% | 25 |
| gpt2/feedback | receiver | 26 | 22 | 48 | 41.1% | 9 |
| gpt2/feedback | shape | 29 | 23 | 52 | 60.1% | 0 |
| gpt2/feedback | combined | 29 | 28 | 57 | 65.9% | 0 |
| gpt2/mixture | raw | 23 | 12 | 35 | 23.7% | 25 |
| gpt2/mixture | receiver | 26 | 22 | 48 | 41.1% | 9 |
| gpt2/mixture | shape | 29 | 23 | 52 | 60.1% | 0 |
| gpt2/mixture | combined | 29 | 28 | 57 | 65.9% | 0 |

## Matched differences against the model-free count prior

Wins and losses are changes in exact match at the same sites. The two-sided
exact sign test uses only discordant pairs. These are descriptive comparisons
on a selected sample, without multiplicity or source-dependence correction.

| Combined scorer | Wins | Losses | Ties | p |
|---|---:|---:|---:|---:|
| pythia-70m/frozen | 2 | 2 | 60 | 1.0000 |
| pythia-70m/lora | 1 | 1 | 62 | 1.0000 |
| pythia-70m/feedback | 1 | 1 | 62 | 1.0000 |
| pythia-70m/mixture | 1 | 1 | 62 | 1.0000 |
| SmolLM2-135M/frozen | 2 | 1 | 61 | 1.0000 |
| SmolLM2-135M/lora | 2 | 1 | 61 | 1.0000 |
| SmolLM2-135M/feedback | 2 | 1 | 61 | 1.0000 |
| SmolLM2-135M/mixture | 2 | 1 | 61 | 1.0000 |
| gpt2/frozen | 1 | 0 | 63 | 1.0000 |
| gpt2/lora | 1 | 2 | 61 | 1.0000 |
| gpt2/feedback | 1 | 2 | 61 | 1.0000 |
| gpt2/mixture | 1 | 2 | 61 | 1.0000 |

The shape filter uses inferred receiver, positional argument count and
whether the return value is consumed. Passing it does not establish
semantic correctness. Exact match counts the original method spelling.
