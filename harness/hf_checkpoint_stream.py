"""Small independently verified log frames for token-free checkpoint transport.

The reader must poll continuously: this protocol makes no indefinite log-tail
retention promise. Missing parts, reordered bytes, or source mixing fail closed.
Phase payloads contain the original JSONL bytes, allowing exact reconstruction
against the final aggregate SHA256 rather than merely equivalent parsed rows.
"""
from __future__ import annotations
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time

import hf_receipts as R

PROTOCOL = "prlm.checkpoint.frames.v1"
MAX_COMPRESSED_PART = 480 * 1024
MAX_FRAME_LINES = 80
PACE_SECONDS = 30
_last_emit = 0.0
_sequence = 0


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _parts(data):
    if len(gzip.compress(data, mtime=0)) <= MAX_COMPRESSED_PART:
        return [data]
    middle = len(data) // 2
    if not middle:
        raise ValueError("untransportable payload")
    return _parts(data[:middle]) + _parts(data[middle:])


def emit_bytes(data, metadata, *, pace_seconds=PACE_SECONDS, stream=None):
    """Emit <=80-line parts; metadata is repeated so every part is self-identifying."""
    global _last_emit
    if not 0 <= pace_seconds <= 30:
        raise ValueError("invalid frame pacing")
    parts, offset = _parts(data), 0
    logical = dict(metadata, payload_sha256=sha(data), payload_bytes=len(data), parts=len(parts))
    logical_id = sha(canonical(logical).encode())
    emitted = []
    for index, part in enumerate(parts):
        frame = dict(logical, protocol=PROTOCOL, logical_id=logical_id, part=index,
                     offset=offset, part_bytes=len(part), part_sha256=sha(part))
        with tempfile.TemporaryDirectory(prefix="prlm-frame-") as directory:
            root = Path(directory)
            (root / "payload.bin").write_bytes(part)
            (root / "FRAME.json").write_text(canonical(frame))
            # Prepare and bound the entire frame before printing any of it.
            buffer = io.StringIO()
            receipt = R.emit_artifact(root, stream=buffer, max_lines=MAX_FRAME_LINES, chunk_bytes=9 * 1024)
            pause = pace_seconds - (time.monotonic() - _last_emit)
            if pause > 0:
                time.sleep(pause)
            target = stream or __import__("sys").stdout
            target.write(buffer.getvalue())
            target.flush()
            _last_emit = time.monotonic()
            emitted.append(receipt["id"])
        offset += len(part)
    return {"logical_id": logical_id, "frames": emitted, "parts": len(parts)}


def snapshot_metadata(out):
    import hf_run as H
    out = Path(out)
    H.save_checkpoint_identities(out)
    receipt = json.loads((out / "JOB_RECEIPT.json").read_text())
    manifest = H.save_artifact_manifest(out, receipt)
    receipt["retained_manifest_sha256"] = manifest["manifest_sha256"]
    H.save_receipt(out, receipt)
    selected = [name for name in H.retained_files(out) if not name.endswith(".jsonl")]
    selected.append("ARTIFACT_MANIFEST.json")
    return receipt, {name: (out / name).read_text() for name in selected}


def emit_checkpoint(path, start, *, pace_seconds=PACE_SECONDS):
    """Called synchronously after the generator atomically replaces a phase file."""
    global _sequence
    path = Path(path)
    lines = path.read_bytes().splitlines(keepends=True)
    if not 0 <= start < len(lines):
        raise ValueError("invalid completed checkpoint range")
    data = b"".join(lines[start:])
    ids = [json.loads(line)["index"] for line in lines[start:]]
    receipt, files = snapshot_metadata(path.parent)
    _sequence += 1
    return emit_bytes(data, dict(kind="phase", filename=path.name, start=start, ids=ids,
        source_sha=receipt["source_sha"], attempt_id=receipt["attempt_id"], sequence=_sequence,
        snapshot_files=files), pace_seconds=pace_seconds)


def emit_terminal(out):
    receipt, files = snapshot_metadata(out)
    return emit_bytes(b"", dict(kind="terminal", source_sha=receipt["source_sha"],
        attempt_id=receipt["attempt_id"], sequence=0, snapshot_files=files), pace_seconds=0)


def ingest(log, destination):
    """Save every complete unseen frame from a capped log tail; ignore edge fragments."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    current, added = None, []
    for line in R._logical_lines(R._lines(log, R.MAX_LOG_BYTES)):
        if line.startswith(R.BEGIN):
            current = [line]
        elif current is not None:
            current.append(line)
            if line.startswith(R.END):
                identity = line[len(R.END):]
                if not re.fullmatch(r"[0-9a-f]{64}", identity):
                    raise ValueError("invalid frame receipt identity")
                target = destination / identity
                if not target.exists():
                    R.decode_artifact(io.StringIO("\n".join(current) + "\n"), target)
                    if set(p.name for p in target.iterdir()) != {"FRAME.json", "payload.bin"}:
                        raise ValueError("unexpected transport frame files")
                    added.append(identity)
                current = None
    return added


def logical_records(directory):
    groups = {}
    for path in sorted(Path(directory).iterdir()):
        if not path.is_dir() or path.is_symlink():
            raise ValueError("unsafe frame directory")
        frame = json.loads((path / "FRAME.json").read_text())
        part = (path / "payload.bin").read_bytes()
        if frame.get("protocol") != PROTOCOL or frame.get("part_sha256") != sha(part) or frame.get("part_bytes") != len(part):
            raise ValueError("frame payload identity mismatch")
        common = {k: v for k, v in frame.items() if k not in ("protocol", "logical_id", "part", "offset", "part_bytes", "part_sha256")}
        if frame.get("logical_id") != sha(canonical(common).encode()):
            raise ValueError("logical metadata identity mismatch")
        group = groups.setdefault(frame["logical_id"], (common, {}))
        index = frame.get("part")
        if type(index) is not int or not 0 <= index < common["parts"]:
            raise ValueError("invalid part index")
        if index in group[1] and group[1][index] != (frame["offset"], part):
            raise ValueError("conflicting repeated logical part")
        group[1][index] = (frame["offset"], part)
    result, missing = [], []
    for identity, (meta, parts) in groups.items():
        if set(parts) != set(range(meta["parts"])):
            missing.append(identity)
            continue
        offset, chunks = 0, []
        for index in range(meta["parts"]):
            position, data = parts[index]
            if position != offset:
                raise ValueError("logical payload has a gap or overlap")
            chunks.append(data)
            offset += len(data)
        data = b"".join(chunks)
        if len(data) != meta["payload_bytes"] or sha(data) != meta["payload_sha256"]:
            raise ValueError("logical payload digest mismatch")
        result.append((meta, data))
    return result, missing


def assemble(directory, destination, *, allow_partial=False):
    """Recreate exact final aggregate bytes in a NEW directory, never infer rows."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError("assembly destination already exists")
    records, missing = logical_records(directory)
    terminal = [m for m, _ in records if m["kind"] == "terminal"]
    if len(terminal) != 1:
        if not allow_partial or terminal:
            raise ValueError("one complete terminal record is required")
        candidates = [m for m, _ in records if m["kind"] == "phase"]
        if not candidates:
            raise ValueError("no complete checkpoint snapshot")
        terminal = [max(candidates, key=lambda m: m["sequence"])]
    chosen = terminal[0]
    files = chosen["snapshot_files"]
    receipt = json.loads(files["JOB_RECEIPT.json"])
    if (receipt.get("source_sha"), receipt.get("attempt_id")) != (chosen["source_sha"], chosen["attempt_id"]):
        raise ValueError("terminal receipt/source identity mismatch")
    manifest = json.loads(files["ARTIFACT_MANIFEST.json"])
    if manifest.get("manifest_sha256") != sha(canonical({k: v for k, v in manifest.items() if k != "manifest_sha256"}).encode()):
        raise ValueError("terminal manifest digest mismatch")
    if receipt.get("retained_manifest_sha256") != manifest["manifest_sha256"] or manifest.get("source_sha") != chosen["source_sha"] or manifest.get("attempt_id") != chosen["attempt_id"]:
        raise ValueError("terminal manifest/receipt binding mismatch")
    assembled = {name: data.encode() for name, data in files.items()}
    for filename, expected in manifest["files"].items():
        if not filename.endswith(".jsonl"):
            continue
        blocks = {}
        for meta, data in records:
            if meta["kind"] != "phase" or meta.get("filename") != filename or (meta["source_sha"], meta["attempt_id"]) != (chosen["source_sha"], chosen["attempt_id"]):
                continue
            if allow_partial and meta["sequence"] > chosen["sequence"] and chosen["kind"] != "terminal":
                continue
            start = meta["start"]
            if start in blocks and blocks[start] != (meta["ids"], data):
                raise ValueError("conflicting phase chunk")
            if [json.loads(line)["index"] for line in data.splitlines()] != meta["ids"]:
                raise ValueError("phase chunk row identity mismatch")
            blocks[start] = (meta["ids"], data)
        offset, chunks = 0, []
        for start, (ids, data) in sorted(blocks.items()):
            if type(start) is not int or start != offset:
                raise ValueError("phase chunk gap or overlap")
            chunks.append(data)
            offset += len(ids)
        assembled[filename] = b"".join(chunks)
    for name, expected in manifest["files"].items():
        data = assembled.get(name)
        if data is None or len(data) != expected["bytes"] or sha(data) != expected["sha256"]:
            raise ValueError(f"missing or changed assembled artifact: {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".assemble-", dir=destination.parent) as directory:
        stage = Path(directory) / "result"
        stage.mkdir()
        for name, data in assembled.items():
            safe = R._name(name)
            target = stage / safe
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        os.rename(stage, destination)
    return {"source_sha": chosen["source_sha"], "attempt_id": chosen["attempt_id"],
            "files": len(assembled), "terminal": chosen["kind"] == "terminal",
            "unassembled_partial_logical_records": missing}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    take = operations.add_parser("ingest")
    take.add_argument("frames")
    take.add_argument("logs", nargs="+")
    build = operations.add_parser("assemble")
    build.add_argument("frames")
    build.add_argument("destination")
    build.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.operation == "ingest":
        added = [identity for path in args.logs for identity in ingest(path, args.frames)]
        records, missing = logical_records(args.frames)
        result = dict(added=len(added), complete_logical_records=len(records), incomplete_logical_records=missing)
    else:
        result = assemble(args.frames, args.destination, allow_partial=args.allow_partial)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
