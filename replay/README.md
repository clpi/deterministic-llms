# Replay inputs

The recorded step files and the model file the replay runs
on. Until 2026-11-29 these lived only in a scratch folder on
the machine that first ran the harness (the run script's
/tmp/claude-0 paths) and were never committed, so the
2,280-step replay could not be re-run from this repository
by anyone. They are committed here now, each file split into
50 MiB parts beside a manifest, because the host refuses
single files over 100 MB. join.py reassembles them and
verifies every part and every whole file against the
manifest.

## What is here

- t1-prlm0.bin and t3-theta.bin: the step files of the
  replay phase, 840 and 1,440 steps.
- t1-theta.bin, t3-topic.bin, t3-end.bin, t3-ban.bin: the
  step files of the sparse reweighting check, 840, 480,
  480, and 480 steps.
- gpt2-lm-head-10.onnx: the model file, byte for byte the
  file pinned in log record 0 (its hash below equals the
  recorded pin exactly; it was recovered from the source
  the record names).
- manifest.json: byte counts and hashes, recorded and
  committed, per file and per part.
- regen.py: the driver that regenerated the step files,
  segment by segment, from the harness at the verification
  pin 6151727a.

## Provenance of the step files: regenerated, not original

The original step files were searched for on 2026-11-29 —
this machine, the MacBook Pro, and the Mac mini route — and
not found; the scratch folder that held them is gone. The
files here were regenerated the same day by re-running the
harness's own recording runs at pin 6151727a, on the model
file above and the tokenizer files at their recorded pins.

The comparison against the log's recorded receipts, stated
exactly:

- Every byte count matches the recorded count exactly, all
  six files.
- Every replay tally matches the recorded tally exactly:
  840 of 840 and 1,440 of 1,440 picks agree, with the same
  agreeRe, reEqRec, certified, changed, and bound counts,
  and the sparse files at 840 of 840 and 480 of 480 each.
  The replay verdict — 2,280 of 2,280 — holds on these
  regenerated inputs.
- No file hash matches its recorded hash. The regenerated
  hashes are 6b8d187a (t1, both copies), 887e652b
  (t3-theta), ff2d00c2 (t3-topic), 03ebb018 (t3-end),
  f0739011 (t3-ban); the recorded ones stand in the
  manifest. The cause is measured, not guessed: the
  quantised base scores differ between the two runtime
  builds by one unit (one 256th of a logit) on a small
  share of scores — on the committed fixture's three
  steps, 164, 372, and 85 of 50,257 scores, never more
  than one unit, at one thread and at four threads alike.
  No pick differs anywhere: the generations, the feature
  entries, and every tally above are the same. The
  originals' hashes remain the record of the first run;
  these files are the record of this one, and the two are
  not interchangeable as bytes.

## Running the replay

    python3 join.py
    lean/.lake/build/bin/prlm decide joined/t1-prlm0.bin
    lean/.lake/build/bin/prlm decide joined/t3-theta.bin

Expected lines, as measured on the committed files:
steps 840 agree 840, and steps 1440 agree 1440, exit 0,
with the full tally lines in the manifest.
