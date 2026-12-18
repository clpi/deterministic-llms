# Frozen scoring inputs

These original public dataset bytes make independent scoring reproducible
without a network request. `PUBLICATION.json` and the experiment contract pin
their SHA-256 identities. The experiment uses only the declared question
indices; retaining a complete source file does not enlarge the evaluation
population.

| File | Source revision | Original file | SHA-256 |
|---|---|---|---|
| `gsm8k-test.parquet` | [`openai/gsm8k`, `740312add88f781978c0658806c59bc2815b9866`](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) | `main/test-00000-of-00001.parquet` | `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` |
| `math-test.jsonl` | [`HuggingFaceH4/MATH-500`, `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) | `test.jsonl` | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |

GSM8K originates in [OpenAI's grade-school-math repository](https://github.com/openai/grade-school-math).
Its upstream MIT notice is preserved in `GSM8K-LICENSE.txt`.

The [MATH-500 dataset card](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
identifies the source as the 500-problem MATH split in
[OpenAI's PRM800K repository](https://github.com/openai/prm800k#math-splits),
derived from the [MATH benchmark](https://github.com/hendrycks/math).
Their upstream MIT notices are preserved in `PRM800K-LICENSE.txt` and
`MATH-LICENSE.txt`, respectively.

The original license texts were retrieved from:

- https://github.com/openai/grade-school-math/blob/master/LICENSE
- https://github.com/openai/prm800k/blob/main/LICENSE
- https://github.com/hendrycks/math/blob/main/LICENSE
