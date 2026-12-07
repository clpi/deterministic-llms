# Historical HF evidence and current scientific dependencies

The completed HF campaign is a historical scientific record. Its original
manifest also covers the project source, documentation and CI configuration
that existed at commit `578aab0bb86667ef5bab2351d87747887dd9befb`, tree
`f8a5b5f2840d7fe1b4f1939d2d5874749b5c2ff2`. Updating the current architecture
therefore makes the original whole-checkout command reject those changed
documents, even when every raw result and scientific dependency is unchanged.

The current verification entry point preserves the original manifest and
verifier bytes. It checks current scientific dependencies, reconstructs the
exact broader historical source inventory, and runs the original audit there.

```sh
python harness/verify_historical_cut.py --audit --scoring
```

The earlier `verify_historical_cut.py` command and the newer
`verify_hf_reviewed_cut.py` command now share one implementation and both support
`--audit --scoring`. CI runs that complete gate once. The scoring reproduction
check verifies its original cohorts, raw artifacts, observation phases and
scoring results in the same isolated reviewed source view.

## Exact boundary

| Material | What is checked |
| --- | --- |
| Original `SHA256SUMS.json` and `verify.py` | Exact pinned bytes, before any original verification code executes. |
| Current scientific dependency closure | The unchanged verifier extracts its original required records from the current checkout and checks all 117 files, totaling 22,538,252 bytes. |
| Scientific source and contracts | All 11 source/contract members in that closure must match current bytes, including the frozen cascade, cascade/paired analysis and their contracts. |
| Other pinned campaign contracts and documents | All 14 original `tasks/` members also match current bytes, preserving the additional constraint introduced with retained search. A new architecture contract outside that historical inventory may evolve. |
| Broader reviewed project source | Exactly 225 manifest members outside `out/` and `replay/`, totaling 2,539,013 original bytes, are retained as a UTF-8 text snapshot. |
| Current retained evidence | Every other original manifest member is a current regular file, hardlinked into the temporary historical view. |
| Complete original audit | The unchanged verifier checks all 469 historical-cut files, totaling 36,184,440 bytes, and replays the original frozen cascade and paired analysis. |

The scientific source members also appear in the historical snapshot, but they
must first pass the current closure check. Archiving them cannot conceal a
changed current scientific auditor or contract. A missing or changed evidence
file has no Git, source-snapshot or archive fallback.

The text snapshot is
[`REVIEWED_SOURCE.json`](../../out/value/hf-reviewed-cut/REVIEWED_SOURCE.json).
Its exact membership and every member's size and hash are validated against the
unchanged original manifest. The pinned
[`REVIEWED_CUT.json`](../../out/value/hf-reviewed-cut/REVIEWED_CUT.json)
records the reviewed commit/tree, original verifier/manifest identities and
snapshot identity. All 225 members were independently compared with the
declared Git commit.

## Verification sequence

1. Validate the original manifest, verifier, descriptor and snapshot pins.
2. Check the current scientific closure and every original campaign contract
   using the checked original code.
3. Stage exact historical source bytes and current regular evidence files in
   a temporary view on the same filesystem.
4. Run the original verifier in a fresh `python -I -B` subprocess rooted in that
   view. Its audit imports cannot reuse the caller's module cache or `PYTHONPATH`.
5. With `--scoring`, verify the original scorer bundles in that same isolated
   view; no current implementation is substituted for historical scoring code.
6. Recheck the current scientific closure and campaign contracts after replay.

The trust anchor remains the reviewed code and Git pin. These hashes detect
changes relative to that trusted reference; they do not authenticate an
arbitrary writer who replaces the wrapper and all of its premises. Temporary
view construction fails if regular files or hardlinks are unavailable.

## Negative controls and claims

The original focused suite has 13 tests. It rejects changed original verifier/manifest
bytes, snapshot tampering, self-consistent snapshot rehash attempts, missing or
additional members, attempts to archive evidence as source, changed current
scientific source/contracts/data, changed non-source evidence outside the
required closure, missing files and symlinks. It also checks inode separation
for historical source, current evidence hardlinks, and isolation from poisoned
parent imports. Changing only current architecture documentation is allowed;
the historical view still contains the exact reviewed version. Four additional
compatibility controls check the converged command, scoring/audit flags, evolving
architecture contracts and the continued immutability of campaign documents.

The [supplemental receipt](../../results/joint-decision/archive-compatibility.json)
binds the commands, observed results, final source bytes, test log and complete
audit result for the original adapter. It is separate from the earlier 498-test
core-runtime gate. Later integration qualification is recorded separately so
these historical receipts are not rewritten to approve newer source bytes.

`verified: true` establishes consistency of the retained evidence and its
scientific dependencies. The original `scientific_controls_passed: false`
remains false and visible in the nested result. The audit does not regrade
mathematical judgments, run a model, spend money or supply evidence of a new
model-quality improvement. Current runtime behavior is qualified by current
tests and proofs, not by substituting new code into the old experiment.
