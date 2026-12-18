# Partial secondary CPU cohort — unscored

These **22 of the declared 100 Qwen3-4B-Base problems** are retained from
[GitHub Actions run 47518672165](https://github.com/clpi/deterministic-llms/actions/runs/47518672165)
at source commit `512514165fcee95ab5fe32b54f457f173850cd13`.
They are kept separately from the complete 500-problem primary cohort.

`manifest.json` names the exact indices, model/data identities, original
artifact IDs and ZIP digests, JSONL shard digests, and compressed/expanded
combined-data hashes. Each downloaded ZIP matched GitHub's reported
SHA-256. The combined gzip preserves the original JSON bytes, sorted by
problem index.

No secondary accuracy, pooled result, complete amendment-15 result, or
GPU equivalence result is claimed from this partial capture. The primary
reproduction script never reads this directory. Completing this cohort
requires the remaining original shards, exact index coverage, compatible
provenance, and the declared replay/alignment controls before scoring the
full secondary and pooled populations.
