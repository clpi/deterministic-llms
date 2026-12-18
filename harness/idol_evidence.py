"""Streaming, deterministic Git publication of completed Idol evidence.

    python harness/idol_evidence.py pack BUNDLE PARTS --analysis ANALYSIS --replay REPLAY
    python harness/idol_evidence.py unpack PARTS RESTORED --manifest-sha256 SHA256

The archive preserves file bytes under bundle/, analysis/ and replay/ roots.
It normalizes file modes/owners/timestamps and does not preserve empty dirs.
Portable USTAR paths are required; extended headers and links are refused.
Compressed parts are at most 1 MiB. No fixed total raw/archive size cap is imposed.
Neither operation modifies its inputs or loads the archive into memory.
Use pack's manifest_file_sha256 output as the unpack command's manifest pin.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import tempfile

from hf_receipts import _name
from idol_prlm_verify import _json, canonical, digest, integer, require


SCHEMA = "prlm.idol-evidence.v1"
PART_BYTES = 1024 * 1024
BUFFER_BYTES = 64 * 1024
MANIFEST = "MANIFEST.json"


def hashed(stream):
    result, size = hashlib.sha256(), 0
    while data := stream.read(BUFFER_BYTES):
        result.update(data)
        size += len(data)
    return {"sha256": result.hexdigest(), "bytes": size}


def manifest_id(value):
    return hashlib.sha256(canonical({key: item for key, item in value.items()
                                     if key != "manifest_sha256"}).encode()).hexdigest()


def part_name(index):
    return "evidence.tar.gz.part" + format(index, "04d")


def open_regular(root, name):
    """Open a relative regular file without following directory or file links."""
    parts = _name(name).split("/")
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = following
        opened = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
        if not stat.S_ISREG(os.fstat(opened).st_mode):
            os.close(opened)
            raise ValueError("evidence input is not a regular file")
        return os.fdopen(opened, "rb")
    finally:
        os.close(descriptor)


def members(roots):
    require(set(roots) <= {"bundle", "analysis", "replay"} and "bundle" in roots,
            "bundle and optional separate analysis/replay roots required")
    result = {}
    for prefix, root in sorted(roots.items()):
        root = Path(root)
        require(root.is_dir() and not root.is_symlink(), "regular source directory required")
        before = len(result)
        for path in sorted(root.rglob("*")):
            require(not path.is_symlink(), "symlink evidence refused")
            if path.is_dir():
                continue
            require(path.is_file(), "nonregular evidence refused")
            relative = _name(path.relative_to(root).as_posix())
            result[_name(prefix + "/" + relative)] = (root, relative)
        require(len(result) > before, "empty evidence root: " + prefix)
    return dict(sorted(result.items()))


def header(name, size):
    info = tarfile.TarInfo(_name(name))
    info.size, info.mode, info.mtime, info.uid, info.gid = size, 0o644, 0, 0, 0
    info.uname = info.gname = ""
    # Validate portable path representation before writing any archive bytes.
    info.tobuf(format=tarfile.USTAR_FORMAT, encoding="utf-8", errors="strict")
    return info


class PartWriter:
    def __init__(self, directory):
        self.directory, self.file, self.parts = Path(directory), None, []
        self.total, self.total_hash, self.part_hash, self.size = 0, hashlib.sha256(), None, 0

    def finish_part(self):
        if self.file is not None:
            self.file.close()
            index = len(self.parts)
            self.parts.append({"name": part_name(index), "index": index, "offset": self.total - self.size,
                               "bytes": self.size, "sha256": self.part_hash.hexdigest()})
            self.file = None

    def write(self, data):
        view, length = memoryview(data), len(data)
        while view:
            if self.file is None:
                self.file = (self.directory / part_name(len(self.parts))).open("xb")
                self.part_hash, self.size = hashlib.sha256(), 0
            piece = view[:PART_BYTES - self.size]
            self.file.write(piece)
            self.part_hash.update(piece)
            self.total_hash.update(piece)
            self.total += len(piece)
            self.size += len(piece)
            view = view[len(piece):]
            if self.size == PART_BYTES:
                self.finish_part()
        return length

    def flush(self):
        if self.file is not None:
            self.file.flush()


class HashReader:
    def __init__(self, stream):
        self.stream, self.sha, self.size = stream, hashlib.sha256(), 0

    def read(self, size):
        require(integer(size, minimum=0), "bounded evidence read required")
        data = self.stream.read(size)
        self.sha.update(data)
        self.size += len(data)
        return data


def pack(bundle, destination, *, analysis=None, replay=None):
    roots = {name: Path(path).absolute() for name, path in
             (("bundle", bundle), ("analysis", analysis), ("replay", replay)) if path is not None}
    destination = Path(destination).absolute()
    require(not destination.exists() and all(not destination.resolve().is_relative_to(root.resolve()) for root in roots.values()),
            "fresh package directory outside source roots required")
    sources, files = members(roots), {}
    for name, (root, relative) in sources.items():
        with open_regular(root, relative) as stream:
            files[name] = hashed(stream)
        header(name, files[name]["bytes"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".idol-evidence-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "package"
        stage.mkdir()
        writer = PartWriter(stage)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=writer, compresslevel=6, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT,
                                  encoding="utf-8", errors="strict") as archive:
                    for name, (root, relative) in sources.items():
                        with open_regular(root, relative) as stream:
                            reader = HashReader(stream)
                            archive.addfile(header(name, files[name]["bytes"]), reader)
                            require(reader.size == files[name]["bytes"] and reader.sha.hexdigest() == files[name]["sha256"]
                                    and not stream.read(1), "source changed while archiving: " + name)
        finally:
            writer.finish_part()
        require(set(members(roots)) == set(sources), "source file inventory changed during archiving")
        manifest = {"schema": SCHEMA, "roots": sorted(roots), "part_bytes": PART_BYTES,
            "archive": {"format": "ustar+gzip", "compression_level": 6, "mtime": 0,
                        "sha256": writer.total_hash.hexdigest(), "bytes": writer.total},
            "parts": writer.parts, "files": files, "raw_bytes": sum(row["bytes"] for row in files.values())}
        manifest["manifest_sha256"] = manifest_id(manifest)
        (stage / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        os.rename(stage, destination)
    return manifest


def validate(package, expected_manifest_sha256=None):
    package = Path(package)
    with open_regular(package, MANIFEST) as stream:
        data = stream.read()
    require(expected_manifest_sha256 is None or digest(expected_manifest_sha256)
            and hashlib.sha256(data).hexdigest() == expected_manifest_sha256, "external manifest SHA256 differs")
    value = _json(data)
    require(type(value) is dict and set(value) == {"schema", "roots", "part_bytes", "archive", "parts",
            "files", "raw_bytes", "manifest_sha256"} and value["schema"] == SCHEMA
            and value["manifest_sha256"] == manifest_id(value), "manifest identity or schema differs")
    require(value["roots"] == sorted(set(value["roots"])) and set(value["roots"]) <= {"bundle", "analysis", "replay"}
            and "bundle" in value["roots"] and value["part_bytes"] == PART_BYTES, "invalid evidence roots or part size")
    archive, files, parts = value["archive"], value["files"], value["parts"]
    require(set(archive) == {"format", "compression_level", "mtime", "sha256", "bytes"}
            and archive["format"] == "ustar+gzip" and archive["compression_level"] == 6 and archive["mtime"] == 0
            and digest(archive["sha256"]) and integer(archive["bytes"], minimum=1), "invalid archive identity")
    require(type(files) is dict and files and type(parts) is list and parts, "nonempty file and part inventories required")
    for name, record in files.items():
        _name(name)
        require(name.split("/")[0] in value["roots"] and "/" in name
                and set(record) == {"sha256", "bytes"} and digest(record["sha256"])
                and integer(record["bytes"], minimum=0), "invalid raw-file identity")
        require(not any(parent.as_posix() in files for parent in Path(name).parents), "file/directory path collision")
        header(name, record["bytes"])
    require({name.split("/")[0] for name in files} == set(value["roots"])
            and integer(value["raw_bytes"], minimum=0) and value["raw_bytes"] == sum(r["bytes"] for r in files.values()),
            "raw inventory totals differ")
    combined, offset = hashlib.sha256(), 0
    for index, record in enumerate(parts):
        require(type(record) is dict and set(record) == {"name", "index", "offset", "bytes", "sha256"}
                and record["name"] == part_name(index) and type(record["index"]) is int and record["index"] == index
                and type(record["offset"]) is int and record["offset"] == offset
                and integer(record["bytes"], minimum=1, maximum=PART_BYTES) and digest(record["sha256"])
                and (index == len(parts) - 1 or record["bytes"] == PART_BYTES), "missing, reordered or malformed part")
        identity, size = hashlib.sha256(), 0
        with open_regular(package, record["name"]) as stream:
            while block := stream.read(BUFFER_BYTES):
                size += len(block)
                require(size <= PART_BYTES, "oversized evidence part")
                identity.update(block)
                combined.update(block)
        require(size == record["bytes"] and identity.hexdigest() == record["sha256"], "evidence part digest or size differs")
        offset += size
    require({p.name for p in package.iterdir()} == {MANIFEST} | {part["name"] for part in parts},
            "package contains unexpected or missing files")
    require(offset == archive["bytes"] and combined.hexdigest() == archive["sha256"], "combined archive identity differs")
    return value


class PartReader(io.RawIOBase):
    """Recheck every part while streaming; first-pass checks do not permit races."""
    def __init__(self, directory, manifest):
        self.directory, self.manifest, self.index, self.stream = directory, manifest, 0, None
        self.size, self.sha, self.total = 0, None, hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        filled, view = 0, memoryview(buffer)
        while filled < len(view):
            if self.stream is None:
                if self.index == len(self.manifest["parts"]):
                    break
                self.stream = open_regular(self.directory, self.manifest["parts"][self.index]["name"])
                self.sha, self.size = hashlib.sha256(), 0
            chunk = self.stream.read(min(len(view) - filled, BUFFER_BYTES))
            if chunk:
                self.size += len(chunk)
                require(self.size <= self.manifest["parts"][self.index]["bytes"], "part changed during extraction")
                self.sha.update(chunk)
                self.total.update(chunk)
                view[filled:filled + len(chunk)] = chunk
                filled += len(chunk)
            else:
                record = self.manifest["parts"][self.index]
                require(self.size == record["bytes"] and self.sha.hexdigest() == record["sha256"],
                        "part changed during extraction")
                self.stream.close()
                self.stream, self.index = None, self.index + 1
        return filled

    def close(self):
        if self.stream is not None:
            self.stream.close()
        super().close()


class RegularTarInfo(tarfile.TarInfo):
    def _proc_member(self, archive):
        # Reject extensions before tarfile reads their potentially huge bodies.
        require(self.type == tarfile.REGTYPE, "only regular USTAR file members are permitted")
        return super()._proc_member(archive)


def unpack(package, destination, *, manifest_sha256=None):
    package, destination = Path(package).absolute(), Path(destination).absolute()
    require(not destination.exists() and not destination.resolve().is_relative_to(package.resolve()),
            "fresh reconstruction directory outside package required")
    manifest = validate(package, manifest_sha256)
    expected, seen = sorted(manifest["files"]), []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".idol-evidence-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "restored"
        stage.mkdir()
        reader = PartReader(package, manifest)
        with io.BufferedReader(reader, buffer_size=BUFFER_BYTES) as parts:
            with gzip.GzipFile(fileobj=parts, mode="rb") as compressed:
                with tarfile.open(fileobj=compressed, mode="r|", tarinfo=RegularTarInfo,
                                  encoding="utf-8", errors="strict") as archive:
                    for member in archive:
                        name = _name(member.name)
                        require(len(seen) < len(expected) and name == expected[len(seen)],
                                "unexpected, duplicate, missing or reordered archive file")
                        record = manifest["files"][name]
                        require(member.size == record["bytes"] and member.mode == 0o644
                                and member.uid == member.gid == member.mtime == 0
                                and member.uname == member.gname == "", "archive member metadata differs")
                        target = stage / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        identity, length = hashlib.sha256(), 0
                        with archive.extractfile(member) as source, target.open("xb") as output:
                            while block := source.read(BUFFER_BYTES):
                                output.write(block)
                                identity.update(block)
                                length += len(block)
                        require(length == record["bytes"] and identity.hexdigest() == record["sha256"],
                                "raw evidence file identity differs")
                        seen.append(name)
                    padding = 0
                    while block := archive.fileobj.read(BUFFER_BYTES):
                        padding += len(block)
                        require(padding <= tarfile.RECORDSIZE and not any(block), "unexpected trailing archive content")
                expected_tar_size = sum(512 + ((row["bytes"] + 511) // 512) * 512 for row in manifest["files"].values()) + 1024
                expected_tar_size += (-expected_tar_size) % tarfile.RECORDSIZE
                require(compressed.tell() == expected_tar_size, "tar framing length differs")
            require(not parts.read(1) and reader.index == len(manifest["parts"])
                    and reader.total.hexdigest() == manifest["archive"]["sha256"], "archive changed during extraction")
        require(seen == expected, "archive omits declared raw files")
        os.rename(stage, destination)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    encode = commands.add_parser("pack")
    encode.add_argument("bundle")
    encode.add_argument("destination")
    encode.add_argument("--analysis")
    encode.add_argument("--replay")
    decode = commands.add_parser("unpack")
    decode.add_argument("package")
    decode.add_argument("destination")
    decode.add_argument("--manifest-sha256", help="SHA256 of literal MANIFEST.json bytes, not its internal digest field.")
    args = parser.parse_args(argv)
    manifest = (pack(args.bundle, args.destination, analysis=args.analysis, replay=args.replay)
                if args.operation == "pack" else unpack(args.package, args.destination, manifest_sha256=args.manifest_sha256))
    with open_regular(args.destination if args.operation == "pack" else args.package, MANIFEST) as stream:
        manifest_file_sha256 = hashed(stream)["sha256"]
    print(canonical({"schema": SCHEMA, "operation": args.operation, "parts": len(manifest["parts"]),
                     "files": len(manifest["files"]), "raw_bytes": manifest["raw_bytes"],
                     "compressed_bytes": manifest["archive"]["bytes"], "manifest_id": manifest["manifest_sha256"],
                     "manifest_file_sha256": manifest_file_sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
