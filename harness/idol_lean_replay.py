"""Replay retained HF integer vectors through compiled Idol and existing Lean.

This runs no model. Each alternate weight decision is conditional on the
original observed token prefix; later logits are not reused after changing it.
The existing Lean definitions check executable correspondence on these inputs.
This is not a compiler-refinement proof or a whole-sequence optimality claim.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import resource
import struct
import subprocess
import sys
import tempfile

import numpy as np

import idol_native as N
import idol_prlm_verify as V


REPOSITORY = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SCHEMA = "prlm.idol-lean-replay.v1"
LEAN_STACK_BYTES = 64 * 1024 * 1024
LEAN_CHILD = """import os, resource, sys
_, hard = resource.getrlimit(resource.RLIMIT_STACK)
resource.setrlimit(resource.RLIMIT_STACK, (int(sys.argv[1]), hard))
os.execv(sys.argv[2], sys.argv[2:])
"""
LEAN_SOURCES = ("Main.lean", "Prlm/Core.lean", "Prlm/AlgoSearch.lean", "Prlm/Sparse.lean",
                "Prlm/Robust.lean", "lakefile.lean", "lean-toolchain")
TALLY_FIELDS = {"steps", "agree", "agreeRe", "reEqRec", "certified", "boundStable",
                "boundStableRight", "changed", "sparseEq", "support", "work", "workMax"}
STEP = re.compile(r"step (\d+) pick (-?\d+) harness (-?\d+) margin (none|-?\d+) "
                  r"certified (true|false) re (-?\d+) rec (-?\d+) harnessRe (-?\d+) bound (true|false)")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _i32(value):
    V.require(type(value) is int and -(1 << 31) <= value < (1 << 31), "exact signed-i32 replay value required")
    return value


def encode_step(base, theta, delta, entries, pick, reweighted_pick):
    """Encode the existing lean/Main.lean format; never hardcode GPT-2's V."""
    V.require(type(base) is list and 0 < len(base) < (1 << 32), "nonempty replay vocabulary required")
    V.require(type(theta) is list and type(delta) is list and len(theta) == len(delta)
              and len(theta) < (1 << 32), "matching finite weight and delta vectors required")
    V.require(type(entries) is list and len(entries) < (1 << 32), "finite sparse entries required")
    n, axes = len(base), len(theta)
    parts = [struct.pack("<II", n, axes), struct.pack("<" + str(n) + "i", *map(_i32, base)),
             struct.pack("<" + str(axes) + "i", *map(_i32, theta)),
             struct.pack("<" + str(axes) + "i", *map(_i32, delta)), struct.pack("<I", len(entries))]
    seen = set()
    for entry in entries:
        V.require(type(entry) in (list, tuple) and len(entry) == 3, "sparse token/axis/value triple required")
        token, axis, value = map(_i32, entry)
        V.require(0 <= token < n and 0 <= axis < axes and (token, axis) not in seen,
                  "duplicate or out-of-range sparse feature")
        seen.add((token, axis))
        parts.append(struct.pack("<iii", token, axis, value))
    V.require(0 <= _i32(pick) < n and 0 <= _i32(reweighted_pick) < n, "replay pick outside vocabulary")
    parts.append(struct.pack("<ii", pick, reweighted_pick))
    return b"".join(parts)


def sparse_features(prefix, vocabulary, window=64):
    """Reconstruct the two declared axes without importing the model driver."""
    V.token_bytes(prefix)
    V.require(type(vocabulary) is int and vocabulary >= 2
              and all(token < vocabulary for token in prefix), "prefix outside replay vocabulary")
    V.require(type(window) is int and window > 0, "positive repetition window required")
    repeated = Counter(prefix[-window:])
    followers = set()
    if len(prefix) >= 3:
        pair = tuple(prefix[-2:])
        followers = {prefix[index + 2] for index in range(len(prefix) - 2)
                     if tuple(prefix[index:index + 2]) == pair}
    entries = [(token, 0, -count) for token, count in repeated.items()]
    entries.extend((token, 1, -1) for token in followers)
    return sorted(entries)


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def export_replay(directory, output, *, selector=None):
    """Validate retained evidence and export every retained raw audit vector."""
    root, output = Path(directory), Path(output)
    verification = V.verify(root)
    selector = N.Selector() if selector is None else selector
    rows_path = V.artifact(root, "records.jsonl")
    rows = V.json_lines(rows_path)
    identities = {}
    for model in sorted({row["model_key"] for row in rows}):
        metadata_path = root / "models" / (model + ".json")
        if metadata_path.exists():
            metadata_path = V.artifact(root, "models/" + model + ".json")
            metadata = V._json(metadata_path.read_bytes())
            V.require(metadata["native"] == selector.identity,
                      "retained model used a different Idol selector or execution identity")
            identities[model] = file_hash(metadata_path)
    output.mkdir(parents=True, exist_ok=True)
    V.require(not any((output / name).exists() for name in ("steps.bin", "steps.json", "REPLAY.json")),
              "replay output already exists")
    steps = []
    with tempfile.NamedTemporaryFile(prefix="steps-", dir=output, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                if row["native"] is None:
                    continue
                trace_name = row["native"].get("trace_path", "traces/" + V.sha(row["run_id"].encode()) + ".jsonl")
                trace_path = V.artifact(root, trace_name)
                trace_bytes = trace_path.read_bytes()
                trace_hash = V.sha(trace_bytes)
                V.require(trace_hash == row["native"]["trace_sha256"], "trace changed during replay export")
                trace = [V._json(line) for line in trace_bytes.splitlines() if line.strip()]
                for item in trace:
                    if item.get("raw_base_path") is None:
                        continue
                    ordinal = item["step"]
                    prefix = row["input_ids"] + row["output_ids"][:ordinal]
                    vocabulary = item["selection"]["visited"]
                    raw_path = V.artifact(root, item["raw_base_path"])
                    compressed_hash = file_hash(raw_path)
                    with gzip.open(raw_path, "rb") as raw_stream:
                        raw = raw_stream.read(vocabulary * 4 + 1)
                    V.require(len(raw) == vocabulary * 4 and V.sha(raw) == item["base_sha256"],
                              "retained vector changed during replay export")
                    V.require(file_hash(raw_path) == compressed_hash, "compressed vector changed during replay export")
                    base = np.frombuffer(raw, dtype="<i4").astype(np.int64)
                    theta = list(row["invocation"]["weights"])
                    alternate = [0, 0] if any(theta) else [32, 256]
                    delta = [new - old for new, old in zip(alternate, theta)]
                    entries = sparse_features(prefix, vocabulary, row["invocation"]["repetition_window"])
                    features = np.zeros((vocabulary, 2), dtype=np.int64)
                    for token, axis, value in entries:
                        features[token, axis] = value
                    original = selector.select(base, features, np.asarray(theta, dtype=np.int64))
                    changed = selector.select(base, features, np.asarray(alternate, dtype=np.int64))
                    V.require(original == item["selection"], "compiled Idol no longer reproduces retained selection")
                    V.require(changed == V.score_selection(base.tolist(), prefix, alternate),
                              "compiled Idol alternate weight decision differs from independent integer oracle")
                    record = encode_step(base.tolist(), theta, delta, entries, original["token"], changed["token"])
                    stream.write(record)
                    steps.append({"record": len(steps) + 1, "run_id": row["run_id"], "model_key": row["model_key"],
                                  "step": ordinal, "vocabulary": vocabulary, "prefix_sha256": V.sha(V.token_bytes(prefix)),
                                  "base_sha256": V.sha(raw), "raw_base_path": item["raw_base_path"],
                                  "compressed_base_sha256": compressed_hash, "trace_path": trace_name,
                                  "trace_sha256": trace_hash, "weights": theta,
                                  "alternate_weights": alternate, "delta": delta, "sparse_entries": len(entries),
                                  "replay_record_sha256": V.sha(record), "original": original, "alternate": changed})
            V.require(bool(steps), "no retained raw model vectors to replay")
            V.require(file_hash(rows_path) == verification["records_sha256"], "inference rows changed during replay export")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(output / "steps.bin")
    _atomic_json(output / "steps.json", steps)
    return {"schema": SCHEMA, "steps": steps, "native": selector.identity,
            "records_sha256": verification["records_sha256"], "models_sha256": identities,
            "retained_evidence_verification": verification, "replay_sha256": file_hash(output / "steps.bin"),
            "step_records_sha256": file_hash(output / "steps.json")}


def check_output(stdout, steps):
    """Check every verbose Lean observation, not just its process exit status."""
    lines = stdout.splitlines()
    V.require(len(lines) == len(steps) + 1, "Lean output does not cover every replay step")
    bounds = 0
    for index, (line, step) in enumerate(zip(lines[:-1], steps), 1):
        match = STEP.fullmatch(line)
        V.require(match is not None, "unrecognized Lean step output")
        number, pick, harness, margin, certified, alternate, recomputed, harness_re, bound = match.groups()
        original, changed = step["original"], step["alternate"]
        V.require(int(number) == index and int(pick) == int(harness) == original["token"], "Lean original pick differs")
        V.require((None if margin == "none" else int(margin)) == original["margin"]
                  and (certified == "true") == original["unique"], "Lean margin or uniqueness differs")
        V.require(int(alternate) == int(recomputed) == int(harness_re) == changed["token"],
                  "Lean reweighting differs from compiled Idol")
        bounds += bound == "true"
    parts = lines[-1].split()
    V.require(len(parts) == len(TALLY_FIELDS) * 2 and set(parts[::2]) == TALLY_FIELDS,
              "incomplete or duplicated Lean tally")
    tally = {name: int(value) for name, value in zip(parts[::2], parts[1::2])}
    V.require(all(value >= 0 for value in tally.values()), "negative Lean tally")
    V.require(all(tally[name] == len(steps) for name in ("steps", "agree", "agreeRe", "reEqRec", "sparseEq")),
              "Lean correspondence checks did not all pass")
    V.require(tally["certified"] == sum(step["original"]["unique"] for step in steps)
              and tally["changed"] == sum(step["original"]["token"] != step["alternate"]["token"] for step in steps)
              and tally["boundStable"] == tally["boundStableRight"] == bounds, "Lean auxiliary tally differs")
    return tally


def run_checker(lean, source, *, timeout=300):
    """Give large-vocabulary Lean lists a bounded child stack, preserving hard limits.

    A fresh Python child sets its own limit before exec. No preexec_fn runs
    after a fork of the host process, which may already have Wasmtime threads.
    The caller's process limits remain unchanged.
    """
    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    effective = LEAN_STACK_BYTES if hard == resource.RLIM_INFINITY else min(LEAN_STACK_BYTES, hard)
    V.require(effective > 0, "positive child stack budget required")
    command = [sys.executable, "-c", LEAN_CHILD, str(effective), str(Path(lean).resolve()),
               "decide", str(Path(source).resolve()), "-v"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    return completed, {"requested_soft_bytes": LEAN_STACK_BYTES, "effective_soft_bytes": effective,
                       "inherited_hard_bytes": None if hard == resource.RLIM_INFINITY else hard,
                       "hard_limit_changed": False, "scope": "checker child only"}


def replay(directory, output, *, lean=None, selector=None, timeout=300):
    """Run the existing compiled checker on an exact, pinned retained source cut."""
    output = Path(output)
    lean = (REPOSITORY / "lean" / ".lake" / "build" / "bin" / "prlm" if lean is None else Path(lean)).resolve()
    V.require(lean.is_file(), "compiled Lean prlm checker required; run lake build prlm first")
    executable_hash = file_hash(lean)
    result = export_replay(directory, output, selector=selector)
    completed, stack_budget = run_checker(lean, output / "steps.bin", timeout=timeout)
    (output / "lean.stdout.txt").write_text(completed.stdout)
    (output / "lean.stderr.txt").write_text(completed.stderr)
    V.require(completed.returncode == 0, "Lean rejected the recorded replay: " + completed.stderr[:1000])
    tally = check_output(completed.stdout, result["steps"])
    V.require(file_hash(lean) == executable_hash and file_hash(output / "steps.bin") == result["replay_sha256"],
              "checker executable or replay bytes changed during execution")
    report = {key: value for key, value in result.items() if key != "steps"}
    report.update({"verified": True, "steps": len(result["steps"]), "lean_tally": tally,
                   "lean_binary_sha256": executable_hash, "lean_command": ["prlm", "decide", "steps.bin", "-v"],
                   "lean_child_stack": stack_budget,
                   "lean_source_snapshot_sha256": {name: file_hash(REPOSITORY / "lean" / name) for name in LEAN_SOURCES},
                   "lean_source_binary_mapping": "this replay pins the executable; build provenance is separate",
                   "bridge_sha256": SOURCE_SHA256, "independent_verifier_sha256": file_hash(Path(V.__file__)),
                   "stdout_sha256": file_hash(output / "lean.stdout.txt"), "stderr_sha256": file_hash(output / "lean.stderr.txt"),
                   "scope": "Observed-prefix integer picks and original margins agree across compiled Idol and existing Lean; alternate picks, Lean rescore and sparse reweight agree on those same retained vectors.",
                   "model_forward_calls": 0, "model_logits_independently_recomputed": False,
                   "external_execution_authenticated": False, "whole_sequence_reweighting_established": False,
                   "compiler_refinement_established": False, "new_lean_theorem_added": False})
    _atomic_json(output / "REPLAY.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="retained HF evidence directory")
    parser.add_argument("--output", required=True, help="new replay artifact directory")
    parser.add_argument("--lean", help="compiled existing lean/Main.lean prlm executable")
    parser.add_argument("--timeout", type=int, default=300)
    arguments = parser.parse_args()
    print(json.dumps(replay(arguments.directory, arguments.output, lean=arguments.lean, timeout=arguments.timeout),
                     sort_keys=True, indent=2))
