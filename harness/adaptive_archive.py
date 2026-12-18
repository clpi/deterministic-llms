"""Lossless, bounded-size storage for adaptive JSONL decision receipts.

An xz stream is split into at most 1 MiB files for repository transports. The
descriptor binds every part, the exact reconstructed stream, and the original
uncompressed JSONL bytes/record count. Reading requires only the standard
library and consumes the same record bytes as the former gzip archive.
"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import tempfile


SCHEMA = "prlm.decision-archive.v1"
DESCRIPTOR = "decisions.archive.json"
FILENAME = "decisions.jsonl.xz"
MAX_PART_BYTES = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def load_descriptor(directory):
    value = json.loads((Path(directory) / DESCRIPTOR).read_text())
    require(value.get("schema") == SCHEMA and value.get("compression") == "xz"
            and value.get("filename") == FILENAME, "unsupported decision archive")
    width = value.get("part_bytes")
    require(type(width) is int and 0 < width <= MAX_PART_BYTES, "invalid archive part size")
    for name in ("compressed", "uncompressed"):
        entry = value[name]
        require(type(entry["bytes"]) is int and entry["bytes"] >= 0 and _valid_hash(entry["sha256"]), "invalid archive identity")
    require(type(value["uncompressed"]["records"]) is int and value["uncompressed"]["records"] >= 0,
            "invalid archive record count")
    parts = value["parts"]
    require(isinstance(parts, list) and parts and len(parts) == (value["compressed"]["bytes"] + width - 1) // width,
            "missing or unexpected archive parts")
    for index, part in enumerate(parts):
        expected = min(width, value["compressed"]["bytes"] - index * width)
        require(part.get("name") == f"{FILENAME}.part-{index:04d}" and type(part.get("bytes")) is int
                and part["bytes"] == expected and _valid_hash(part.get("sha256")), "invalid part identity or order")
    return value


def _copy_compressed(directory, descriptor, target):
    sha, total = hashlib.sha256(), 0
    for part in descriptor["parts"]:
        path = Path(directory) / part["name"]
        require(path.is_file() and not path.is_symlink(), "missing/nonregular archive part")
        data = path.read_bytes()
        require(len(data) == part["bytes"] and hashlib.sha256(data).hexdigest() == part["sha256"], "archive part hash or size mismatch")
        sha.update(data)
        total += len(data)
        target.write(data)
    require(total == descriptor["compressed"]["bytes"] and sha.hexdigest() == descriptor["compressed"]["sha256"],
            "reconstructed archive hash mismatch")


def iter_lines(directory):
    """Yield exact JSONL bytes; exhaustion verifies the entire payload identity."""
    descriptor = load_descriptor(directory)
    with tempfile.TemporaryFile() as combined:
        _copy_compressed(directory, descriptor, combined)
        combined.seek(0)
        sha, count, records = hashlib.sha256(), 0, 0
        with lzma.LZMAFile(combined, "rb") as stream:
            for line in stream:
                require(line.endswith(b"\n"), "JSONL record lacks its original newline")
                sha.update(line)
                count += len(line)
                records += 1
                yield line
        expected = descriptor["uncompressed"]
        require(sha.hexdigest() == expected["sha256"] and count == expected["bytes"]
                and records == expected["records"], "uncompressed decision payload identity mismatch")


def pack_xz(path, directory, *, part_bytes=MAX_PART_BYTES):
    """Package an existing xz stream without changing one compressed byte."""
    require(type(part_bytes) is int and 0 < part_bytes <= MAX_PART_BYTES, "invalid archive part size")
    path, directory = Path(path), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload_sha, payload_bytes, records, last = hashlib.sha256(), 0, 0, b""
    with lzma.open(path, "rb") as stream:
        while data := stream.read(1024 * 1024):
            payload_sha.update(data)
            payload_bytes += len(data)
            records += data.count(b"\n")
            last = data[-1:]
    require(not payload_bytes or last == b"\n", "JSONL payload lacks final newline")
    parts, compressed_sha, size = [], hashlib.sha256(), 0
    with path.open("rb") as stream:
        while data := stream.read(part_bytes):
            name = f"{FILENAME}.part-{len(parts):04d}"
            (directory / name).write_bytes(data)
            parts.append({"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            compressed_sha.update(data)
            size += len(data)
    descriptor = {"schema": SCHEMA, "compression": "xz", "filename": FILENAME,
                  "part_bytes": part_bytes, "parts": parts,
                  "compressed": {"bytes": size, "sha256": compressed_sha.hexdigest()},
                  "uncompressed": {"bytes": payload_bytes, "sha256": payload_sha.hexdigest(), "records": records}}
    temporary = directory / (DESCRIPTOR + ".tmp")
    temporary.write_text(json.dumps(descriptor, sort_keys=True, indent=2) + "\n")
    temporary.replace(directory / DESCRIPTOR)
    return descriptor


def write_records(records, directory):
    """Encode canonical records identically to the original JSONL writer."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".adaptive-archive-", dir=directory) as temporary:
        path = Path(temporary) / FILENAME
        with lzma.open(path, "wb", preset=9) as stream:
            for record in records:
                stream.write((json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode())
        return pack_xz(path, directory)


def verify(directory):
    for line in iter_lines(directory):
        json.loads(line)
    descriptor = load_descriptor(directory)
    return {"verified": True, "parts": len(descriptor["parts"]), **descriptor["uncompressed"]}


def rehydrate(directory, destination):
    """Restore the exact xz file to a new path; refuse an existing destination."""
    destination = Path(destination)
    require(not destination.exists() and not destination.is_symlink(), "rehydration destination already exists")
    descriptor = load_descriptor(directory)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".rehydrate-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            _copy_compressed(directory, descriptor, stream)
            stream.flush()
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    try:
        require(not destination.exists() and not destination.is_symlink(), "rehydration destination appeared")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return descriptor["compressed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "rehydrate"))
    parser.add_argument("directory")
    parser.add_argument("destination", nargs="?")
    args = parser.parse_args()
    if args.command == "rehydrate" and not args.destination:
        parser.error("rehydrate requires a new output path")
    print(json.dumps(verify(args.directory) if args.command == "verify" else rehydrate(args.directory, args.destination), indent=2))
