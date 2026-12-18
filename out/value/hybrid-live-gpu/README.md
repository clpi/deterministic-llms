# Actual GPU hybrid inference and persisted replay

Completed on one Hugging Face L40S using the immutable vLLM image and source
`9c89ab695aa4d6019821c6d0a2048a63557ba951`. Provider job:
`6b14e72d5f905d98005ec28f`. All three fixed cases and the terminal artifact were
received with exact manifest checks. The independent raw-observation replay
passes with production model-pin validation enabled.

| Fixed case | Answer | New cheap calls | New strong calls | Logical generated tokens | Newly generated tokens |
|---|---:|---:|---:|---:|---:|
| Small-only arithmetic |42|3|0|68|68|
| Cold quadratic cascade |7|1|1|342|342|
| Identical cascade in a new process |7|0|0|342|0|

The cold and warm cascade decisions and retained observations are identical.
The warm execution reports two cache hits. The original evidence IDs and logical
cost remain342; reuse creates no additional independent votes.

The timed decision region measured17.488s for the small case,119.795s for the
cold cascade and0.002410s for the warm cascade. These are single integration
observations, not an inference-throughput benchmark: cold timing includes model
loading, while context construction, source hashing and cache initialization
precede the decision timer. The complete worker body took172.006s. No claim of
general latency speedup or mathematical accuracy follows from these three cases.

The production adapters use pinned Qwen3-1.7B-Base float32 for the cheap stage
and pinned Nemotron-3-Nano-4B BF16 for escalation. The CUDA diagnostic records
the host-driver precedence fix. All prompt tokens, output tokens, seeds, model
receipts, cache events, source hashes and provider terminal metadata are retained.
This is a custom-problem integration exercise, separate from MATH-500 scoring.

Verify files only, or reproduce the exact historical audit without any model
download or paid job (the audit imports NumPy):

```sh
python out/value/hybrid-live-gpu/reproduce.py --verify-only
python out/value/hybrid-live-gpu/reproduce.py
```

The compressed source snapshot is the exact worker source, including every file
listed by its source manifest. Later harness changes do not silently change this
historical audit.
