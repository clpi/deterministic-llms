"""Bounded offline reconstruction and replay of published relational evidence.

Package an existing ZIP, preserving its bytes, or create a deterministic ZIP:
  python harness/verify_executable_relations_publication.py pack --zip INPUT --outdir PACKAGE
  python harness/verify_executable_relations_publication.py pack --directory EXPORT --outdir PACKAGE
Replay the reviewed catalog (never downloads models or calls a provider):
  python harness/verify_executable_relations_publication.py verify --catalog results/executable-relations-hf/PUBLICATION.json

Catalog schema prlm.executable-relations-publication.v1 has a nonempty runs list.
Each run contains exactly id, kind (complete or partial-negative), phase (dev or
eval), source_sha, contract_sha256, evidence_path, and manifest_sha256. The
repository-relative evidence_path contains MANIFEST.json and <=4 MiB ZIP parts.
Complete archives contain experiment/ and launcher/ at their root. DEV2 partial
archives contain the original partial-evidence/ tree and cannot qualify a run.

CI must fetch the literal producer commits before invoking this offline tool.
Complete replay imports producer modules restored from the pinned Git tree in a
fresh isolated interpreter; current independent-verifier code remains separate.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CATALOG = "results/executable-relations-hf/PUBLICATION.json"
CATALOG_SCHEMA = "prlm.executable-relations-publication.v1"
ARCHIVE_SCHEMA = "prlm.executable-relations-archive.v1"
SCHEMA = "prlm.executable-relations-publication-verification.v1"
PRODUCER = "97cbc219c347a1391e72ef439aaef3a9ef7b9e7d"
PARTIAL_PRODUCER = "6b37cd69f79c86ec653c734b4474f54cabf3fcd8"
PART_BYTES = 4 << 20
BUFFER = 64 << 10
MAX_ARCHIVE = 512 << 20
MAX_RAW = 4 << 30
MAX_FILE = 512 << 20
MAX_FILES = 20000
MAX_MANIFEST = 16 << 20
MAX_DIRECTORY = 16 << 20
MAX_SOURCE = 64 << 20
MAX_SOURCE_FILE = 4 << 20


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def integer(value, low=0, high=None):
    return type(value) is int and value >= low and (high is None or value <= high)


def hexadecimal(value, length=64):
    return type(value) is str and re.fullmatch("[0-9a-f]{" + str(length) + "}", value) is not None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def parse(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def name(value):
    require(type(value) is str and 0 < len(value.encode()) <= 1024 and "\\" not in value
            and ":" not in value and all(ord(char) >= 32 and ord(char) != 127 for char in value),
            "unsafe evidence path")
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.as_posix() == value
            and all(part not in ("", ".", "..") for part in value.split("/")), "noncanonical evidence path")
    return value


@contextmanager
def regular(root, relative):
    """Open without following a symlink in any path component."""
    parts = name(relative).split("/")
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    opened = None
    try:
        for part in parts[:-1]:
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = following
        opened = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
        require(stat.S_ISREG(os.fstat(opened).st_mode), "evidence artifact is not a regular file")
        with os.fdopen(opened, "rb") as stream:
            opened = None
            yield stream
    finally:
        if opened is not None:
            os.close(opened)
        os.close(descriptor)


def read(root, relative, maximum=MAX_MANIFEST):
    with regular(root, relative) as stream:
        data = stream.read(maximum + 1)
    require(len(data) <= maximum, "bounded evidence file exceeded: " + relative)
    return data


def identity(stream, maximum):
    count, result = 0, hashlib.sha256()
    while data := stream.read(BUFFER):
        count += len(data)
        require(count <= maximum, "bounded file size exceeded")
        result.update(data)
    return {"bytes": count, "sha256": result.hexdigest()}


def _zip_bounds(path):
    """Bound the central directory before ZipFile allocates member objects."""
    size = Path(path).stat().st_size
    require(22 <= size <= MAX_ARCHIVE, "archive exceeds compressed byte bound")
    with Path(path).open("rb") as stream:
        stream.seek(max(0, size - 65557))
        tail = stream.read(65557)
    offset = tail.rfind(b"PK\x05\x06")
    require(offset >= 0 and len(tail) - offset >= 22, "ZIP end-of-directory record missing")
    _, disk, directory_disk, local_count, count, directory_bytes, directory_offset, comment = struct.unpack(
        "<4s4H2IH", tail[offset:offset + 22])
    absolute = size - len(tail) + offset
    require(disk == directory_disk == 0 and local_count == count and 1 <= count <= MAX_FILES
            and directory_bytes <= MAX_DIRECTORY and directory_offset + directory_bytes == absolute
            and offset + 22 + comment == len(tail), "multivolume, ZIP64, trailing, or oversized ZIP directory refused")


def zip_inventory(path, *, extract=None, expected=None):
    _zip_bounds(path)
    files, total, folded = {}, 0, set()
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        require(1 <= len(infos) <= MAX_FILES and min(info.header_offset for info in infos) == 0,
                "empty ZIP or prepended executable data refused")
        # Validate every path and declared size before writing any member.
        for info in infos:
            relative = name(info.filename)
            require(info.orig_filename == relative and not info.is_dir() and relative not in files
                    and relative.casefold() not in folded, "duplicate, aliased, or directory ZIP member refused")
            mode = info.external_attr >> 16
            require(stat.S_IFMT(mode) in (0, stat.S_IFREG) and not (info.flag_bits & 1)
                    and info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                    "links, special files, encryption, or unbounded codecs refused")
            require(integer(info.file_size, 0, MAX_FILE) and integer(info.compress_size, 0, MAX_ARCHIVE),
                    "ZIP member exceeds byte bound")
            total += info.file_size
            require(total <= MAX_RAW, "ZIP expanded bytes exceed total bound")
            files[relative] = {"bytes": info.file_size}
            folded.add(relative.casefold())
        for relative in files:
            require(not any(parent.as_posix().casefold() in folded for parent in PurePosixPath(relative).parents),
                    "file/directory collision in ZIP")
        if expected is not None:
            require(set(files) == set(expected) and all(files[key]["bytes"] == expected[key]["bytes"] for key in files),
                    "ZIP file inventory differs from its reviewed manifest")
        for info in infos:
            relative = info.filename
            output = None
            if extract is not None:
                target = Path(extract) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                output = target.open("xb")
            count, result = 0, hashlib.sha256()
            try:
                with archive.open(info) as stream:
                    while data := stream.read(BUFFER):
                        count += len(data)
                        require(count <= info.file_size, "ZIP member expanded beyond its declared length")
                        result.update(data)
                        if output is not None:
                            output.write(data)
            finally:
                if output is not None:
                    output.close()
            require(count == info.file_size, "ZIP member was truncated")
            files[relative] = {"bytes": count, "sha256": result.hexdigest()}
            if expected is not None:
                require(files[relative] == expected[relative], "extracted file digest differs: " + relative)
    return dict(sorted(files.items()))


def _directory_zip(directory, destination):
    root, count, total = Path(directory), 0, 0
    require(root.is_dir() and not root.is_symlink(), "regular source directory required")
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=False) as archive:
        for path in sorted(root.rglob("*")):
            require(not path.is_symlink(), "source symlink refused")
            if path.is_dir():
                continue
            require(path.is_file(), "source special file refused")
            relative = name(path.relative_to(root).as_posix())
            size = path.stat().st_size
            count, total = count + 1, total + size
            require(count <= MAX_FILES and size <= MAX_FILE and total <= MAX_RAW, "source directory exceeds archive bounds")
            item = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            item.create_system, item.external_attr, item.compress_type = 3, (stat.S_IFREG | 0o644) << 16, zipfile.ZIP_DEFLATED
            with regular(root, relative) as source, archive.open(item, "w") as target:
                copied = 0
                while data := source.read(BUFFER):
                    copied += len(data)
                    require(copied <= size, "source file grew beyond its bounded declared length")
                    target.write(data)
                    require(archive.fp.tell() <= MAX_ARCHIVE, "source archive exceeds compressed byte bound")
                require(copied == size, "source file changed length during packaging")
    require(count > 0, "empty evidence directory refused")


def pack(destination, *, archive=None, directory=None):
    require((archive is None) != (directory is None), "choose exactly one existing ZIP or evidence directory")
    destination = Path(destination).absolute()
    require(not destination.exists(), "package destination must be fresh")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="relational-package-", dir=destination.parent) as temporary:
        temporary = Path(temporary)
        copied, stage = temporary / "archive.zip", temporary / "package"
        stage.mkdir()
        if archive is not None:
            archive = Path(archive).absolute()
            with regular(archive.parent, archive.name) as source, copied.open("xb") as target:
                count = 0
                while data := source.read(BUFFER):
                    count += len(data)
                    require(count <= MAX_ARCHIVE, "input ZIP exceeds compressed byte bound")
                    target.write(data)
        else:
            _directory_zip(directory, copied)
        files = zip_inventory(copied)
        parts, combined, offset = [], hashlib.sha256(), 0
        with copied.open("rb") as stream:
            while data := stream.read(PART_BYTES):
                index = len(parts)
                relative = "evidence.zip.part" + str(index).zfill(4)
                (stage / relative).write_bytes(data)
                parts.append({"name": relative, "index": index, "offset": offset,
                              "bytes": len(data), "sha256": sha(data)})
                combined.update(data); offset += len(data)
        manifest = {"schema": ARCHIVE_SCHEMA, "archive": {"format": "zip", "bytes": offset, "sha256": combined.hexdigest()},
                    "parts": parts, "files": files, "raw_bytes": sum(item["bytes"] for item in files.values())}
        encoded = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        require(len(encoded) <= MAX_MANIFEST, "archive manifest exceeds bound")
        (stage / "MANIFEST.json").write_bytes(encoded)
        os.rename(stage, destination)
    return {"manifest_sha256": sha(encoded), "archive": manifest["archive"], "parts": len(parts),
            "files": len(files), "raw_bytes": manifest["raw_bytes"]}


def unpack(package, destination, manifest_sha256):
    package, destination = Path(package), Path(destination)
    require(hexadecimal(manifest_sha256) and not destination.exists(), "external manifest pin and fresh extraction destination required")
    encoded = read(package, "MANIFEST.json")
    require(sha(encoded) == manifest_sha256, "external archive manifest digest differs")
    manifest = parse(encoded)
    require(type(manifest) is dict and set(manifest) == {"schema", "archive", "parts", "files", "raw_bytes"}
            and manifest["schema"] == ARCHIVE_SCHEMA, "unsupported archive manifest")
    info, files, parts = manifest["archive"], manifest["files"], manifest["parts"]
    require(type(info) is dict and set(info) == {"format", "bytes", "sha256"} and info["format"] == "zip"
            and integer(info["bytes"], 22, MAX_ARCHIVE) and hexadecimal(info["sha256"]), "invalid archive identity")
    require(type(files) is dict and 1 <= len(files) <= MAX_FILES and type(parts) is list
            and 1 <= len(parts) <= (MAX_ARCHIVE + PART_BYTES - 1) // PART_BYTES, "bounded nonempty archive inventories required")
    for relative, value in files.items():
        name(relative)
        require(type(value) is dict and set(value) == {"bytes", "sha256"}
                and integer(value["bytes"], 0, MAX_FILE) and hexadecimal(value["sha256"]), "invalid file manifest identity")
    total = sum(value["bytes"] for value in files.values())
    require(integer(manifest["raw_bytes"], 0, MAX_RAW) and manifest["raw_bytes"] == total, "expanded archive bound/total differs")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="relational-unpack-", dir=destination.parent) as temporary:
        temporary = Path(temporary)
        archive, stage = temporary / "archive.zip", temporary / "restored"
        combined, offset, used = hashlib.sha256(), 0, set()
        with archive.open("xb") as target:
            for index, part in enumerate(parts):
                require(type(part) is dict and set(part) == {"name", "index", "offset", "bytes", "sha256"}
                        and type(part["index"]) is int and part["index"] == index
                        and type(part["offset"]) is int and part["offset"] == offset
                        and integer(part["bytes"], 1, PART_BYTES) and hexadecimal(part["sha256"]), "missing, reordered, or malformed archive part")
                relative = name(part["name"])
                require("/" not in relative and relative not in used and relative != "MANIFEST.json", "duplicate or nested archive part")
                used.add(relative)
                data = read(package, relative, PART_BYTES)
                require(len(data) == part["bytes"] and sha(data) == part["sha256"], "archive part digest or size differs")
                combined.update(data); target.write(data); offset += len(data)
                require(offset <= info["bytes"], "archive parts exceed declared compressed bytes")
        require(offset == info["bytes"] and combined.hexdigest() == info["sha256"], "combined archive digest differs")
        require({path.name for path in package.iterdir()} == {"MANIFEST.json"} | used,
                "package contains unlisted or missing artifacts")
        stage.mkdir()
        zip_inventory(archive, extract=stage, expected=files)
        os.rename(stage, destination)
    return manifest


def _git(repository, *arguments):
    try:
        return subprocess.check_output(["git", "--no-replace-objects", *arguments], cwd=repository,
                                       stderr=subprocess.PIPE, timeout=30)
    except (subprocess.SubprocessError, OSError) as error:
        raise ValueError("required immutable producer Git object unavailable; CI must fetch the literal producer commit") from error


def producer_tree(repository, commit):
    require(hexadecimal(commit, 40), "literal producer commit required")
    require(_git(repository, "cat-file", "-t", commit).strip() == b"commit", "source identity is not a commit")
    root = _git(repository, "rev-parse", commit + "^{tree}").decode().strip()
    files = {}
    for record in _git(repository, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if not record:
            continue
        attributes, raw_name = record.split(b"\t", 1)
        mode, kind, blob = attributes.decode().split()
        relative = raw_name.decode()
        selected = (relative.startswith("harness/") and relative.endswith(".py")
                    or relative.startswith("tasks/") and relative.endswith(".json")
                    or relative in ("native/idol/SOURCE.json", "native/idol/select.id", "native/idol/select.wasm"))
        if selected:
            name(relative)
            require(kind == "blob" and mode in ("100644", "100755") and hexadecimal(blob, 40),
                    "producer source tree contains a link or nonregular object")
            files[relative] = blob
    require(files and len(files) <= 2000, "producer source closure missing or oversized")
    return root, files


def restore_producer(repository, commit, destination):
    root, files = producer_tree(repository, commit)
    destination, total, identities = Path(destination), 0, {}
    require(not destination.exists(), "source restore destination must be fresh")
    destination.mkdir()
    for relative, blob in sorted(files.items()):
        size = int(_git(repository, "cat-file", "-s", blob))
        total += size
        require(0 <= size <= MAX_SOURCE_FILE and total <= MAX_SOURCE, "producer source bytes exceed bounded closure")
        data = _git(repository, "cat-file", "blob", blob)
        require(len(data) == size and hashlib.sha1(b"blob " + str(size).encode() + b"\0" + data).hexdigest() == blob,
                "producer Git blob differs from its object identity")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        identities[relative] = {"sha256": sha(data), "bytes": size, "git_blob": blob}
    return {"source_sha": commit, "resolved_root_tree": root, "files": identities}


def validate_producer_files(source, identities):
    for relative, expected in identities["files"].items():
        with regular(source, relative) as stream:
            require(identity(stream, MAX_SOURCE_FILE) == {key: expected[key] for key in ("bytes", "sha256")},
                    "restored executable source was changed: " + relative)


ISOLATED_REPLAY = r"""
import importlib.util,json,os,pathlib,sys
source, verifier, evidence, contract, output = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(source / 'harness'))
spec=importlib.util.spec_from_file_location('independent_relations_replay', verifier)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
result=module.verify(evidence, contract=contract, source_root=source)
for name,item in result['source']['executed_replay_sources'].items():
    if pathlib.Path(item['executed_path']).resolve() != (source / name).resolve():
        raise ValueError('replay imported a module outside the restored producer closure: '+name)
output.write_text(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
"""


def replay_complete(restored, declaration, *, repository=ROOT, timeout=1500):
    require(declaration["source_sha"] == PRODUCER, "complete experiment source differs from the reviewed producer pin")
    require(integer(timeout, 1, 3600), "bounded replay timeout required")
    restored, repository = Path(restored), Path(repository)
    launcher = parse(read(restored, "launcher/SOURCE.json"))
    require(launcher["source_sha"] == declaration["source_sha"]
            and launcher["contract_sha256"] == declaration["contract_sha256"], "publication relabels source or contract")
    require(sha(read(restored, "experiment/CONTRACT.json")) == declaration["contract_sha256"], "published contract bytes differ")
    with tempfile.TemporaryDirectory(prefix="relational-producer-replay-") as temporary:
        temporary = Path(temporary)
        source = temporary / "source"
        mapping = restore_producer(repository, declaration["source_sha"], source)
        require(launcher.get("git_tree") in (mapping["resolved_root_tree"], mapping["source_sha"]),
                "launcher treeish differs from the independently resolved producer tree")
        require(type(launcher.get("files")) is dict and set(launcher["files"]) == set(mapping["files"]),
                "launcher source inventory differs from the pinned producer closure")
        for relative, expected in launcher["files"].items():
            require(mapping["files"].get(relative) == expected, "launcher source path/blob differs from pinned commit: " + relative)
        contract = source / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
        require(sha(contract.read_bytes()) == declaration["contract_sha256"], "pinned producer contains another contract")
        verifier, output = repository / "harness/verify_executable_relations.py", temporary / "VERIFIED.json"
        require(verifier.is_file() and not verifier.is_symlink(), "independent verifier source missing")
        verifier_sha256 = sha(read(verifier.parent, verifier.name, MAX_SOURCE_FILE))
        validate_producer_files(source, mapping)
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        environment.pop("PYTHONPATH", None)
        try:
            observed = subprocess.run([sys.executable, "-I", "-c", ISOLATED_REPLAY, str(source), str(verifier),
                                       str(restored), str(contract), str(output)], cwd=repository, env=environment,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise ValueError("independent publication replay exceeded its declared timeout") from error
        require(observed.returncode == 0, "independent publication replay failed: " + observed.stderr.decode(errors="replace")[-4000:])
        validate_producer_files(source, mapping)
        require(sha(read(verifier.parent, verifier.name, MAX_SOURCE_FILE)) == verifier_sha256,
                "independent verifier source changed during replay")
        result = parse(read(temporary, "VERIFIED.json", 64 << 20))
        require(result.get("verified") is True and result["phase"] == declaration["phase"]
                and result["contract_sha256"] == declaration["contract_sha256"], "independent replay returned another run")
        return {"full_replay": True, "complete_export": True, "verification": result,
                "independent_verifier_sha256": verifier_sha256, "producer_source_sha": mapping["source_sha"],
                "resolved_root_tree": mapping["resolved_root_tree"], "isolated_producer_imports": True}


def replay_partial_negative(restored, declaration, *, repository=ROOT):
    """Verify retained DEV2 negative observations without inventing missing data."""
    require(declaration["phase"] == "dev" and declaration["source_sha"] == PARTIAL_PRODUCER,
            "partial-negative entry is not the reviewed original DEV capture")
    root = Path(restored) / "partial-evidence"
    manifest = parse(read(root, "MANIFEST.json"))
    require(manifest.get("schema") == "prlm.executable-relations.partial-capture.v1"
            and manifest.get("full_export") is False and manifest["source_sha"] == declaration["source_sha"]
            and manifest["contract_sha256"] == declaration["contract_sha256"], "partial evidence was relabeled complete or changed identity")
    inventory = {}
    for item in manifest["files"]:
        relative = name(item["path"])
        require(relative not in inventory and integer(item["bytes"], 0, MAX_FILE) and hexadecimal(item["sha256"]), "invalid partial file identity")
        with regular(root, relative) as stream:
            expected = {key: item[key] for key in ("bytes", "sha256")}
            require(identity(stream, MAX_FILE) == expected, "partial evidence file changed")
        inventory[relative] = expected
    present = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    require(present == set(inventory) | {"MANIFEST.json"}, "partial internal inventory differs")
    missing = parse(read(root, "MISSING.json"))
    validation = parse(read(root, "VALIDATION.json"))
    require(missing.get("full_export") is False and bool(missing.get("missing"))
            and all(validation.get(key) is False for key in ("full_export", "journal_replay", "decoded_text_tokenizer_replay", "neural_forward_reexecution"))
            and validation.get("normalization_successes_credited") == 0,
            "incomplete evidence claims unavailable complete replay or retroactive success")
    require(not (root / "experiment/RESULTS.json").exists() and not (root / "experiment/journals").exists(),
            "partial capture unexpectedly invents missing original results or journals")
    run = parse(read(root, "experiment/RUN.json"))
    terminal = parse(read(root, "provider/JOB_END.json"))
    require(terminal.get("artifact_export_complete") is False
            and terminal["completion"]["sha256"] == sha(read(root, "experiment/RUN.json"))
            and run["contract_sha256"] == declaration["contract_sha256"], "partial terminal/worker identity changed")
    contract_bytes = read(root, "experiment/CONTRACT.json")
    require(sha(contract_bytes) == declaration["contract_sha256"], "partial contract changed")
    _, blobs = producer_tree(repository, declaration["source_sha"])
    producer = parse(read(root, "experiment/SOURCE.json"))
    for relative, expected in producer["files_sha256"].items():
        require(relative in blobs and sha(_git(repository, "cat-file", "blob", blobs[relative])) == expected,
                "partial producer metadata differs from its original Git source")
    events = []
    raw_lines = read(root, "observations/complete-inference-rows.jsonl", 64 << 20).splitlines()
    provenance = parse(read(root, "observations/complete-inference-rows.provenance.json"))
    require(len(raw_lines) == len(provenance) and len({sha(line) for line in raw_lines}) == len(raw_lines),
            "partial inference rows/provenance are missing or duplicated")
    identities = {(item["line_sha256"], item["bytes_without_line_terminator"]) for item in provenance}
    require(identities == {(sha(line), len(line)) for line in raw_lines}, "partial row provenance differs from exact retained bytes")
    for line in raw_lines:
        events.append(parse(line))
    starts, completed = {}, {}
    for event in events:
        require(event["kind"] in ("inference-start", "inference-completed"), "reviewed partial capture contains an unknown event kind")
        target = starts if event["kind"] == "inference-start" else completed
        require(event["generation_id"] not in target, "duplicated partial inference identity")
        target[event["generation_id"]] = event
    require(set(starts) == set(completed) and len(completed) == run["known_provider_attempts"] == 12,
            "partial capture omits declared completed native calls")
    # Reuse only the independent native-vector checker. No candidate parsing or
    # amended program admission is applied to these original strict failures.
    import verify_executable_relations as V
    failures, tokens, vectors, counters = 0, 0, 0, {"forward_calls": 0, "generated_tokens": 0}
    for index, generation_id in enumerate(sorted(completed), 1):
        first, last = starts[generation_id], completed[generation_id]
        require(generation_id == "generation-" + str(index).zfill(6)
                and all(first[key] == last[key] for key in ("request", "raw_prompt", "before"))
                and last["before"] == counters, "partial physical inference chain changed")
        result = last["result"]
        count = len(result["output_ids"])
        require(last["after"] == {key: counters[key] + count for key in counters}, "partial token/forward counters differ")
        counters = last["after"]
        try:
            parse(result["text"])
        except (ValueError, TypeError):
            failures += 1
        checked = V._native_trace(root / "experiment", generation_id, last["request"], result)
        tokens += count; vectors += checked["raw_replayed_steps"]
    require(failures == 12 and counters == run["model_counters"] and tokens == validation["generated_tokens_in_complete_native_results"],
            "original negative outcomes or costs were recredited")
    return {"full_replay": False, "complete_export": False, "partial_integrity_checked": True,
            "historical_successes_credited": 0, "native_calls_retained": len(completed), "generated_tokens_retained": tokens,
            "original_strict_json_rejections": failures, "first_vectors_independently_replayed": vectors,
            "tokenizer_replayed": False, "journals_replayed": False, "source_part_authentication_repeated": False,
            "scope": "Partial negative evidence with byte/provenance consistency and retained integer-vector checks; missing streams, tokenizer assets, Journals and final export prevent complete replay."}


def catalog(repository, relative=CATALOG):
    data = read(repository, name(relative))
    value = parse(data)
    require(type(value) is dict and set(value) == {"schema", "runs"} and value["schema"] == CATALOG_SCHEMA
            and type(value["runs"]) is list and 1 <= len(value["runs"]) <= 32, "nonempty bounded publication catalog required")
    ids, phases = set(), set()
    for run in value["runs"]:
        require(type(run) is dict and set(run) == {"id", "kind", "phase", "source_sha", "contract_sha256", "evidence_path", "manifest_sha256"},
                "invalid publication run declaration")
        require(type(run["id"]) is str and re.fullmatch(r"[a-z0-9_-]+", run["id"]) and run["id"] not in ids
                and run["kind"] in ("complete", "partial-negative") and run["phase"] in ("dev", "eval"), "duplicate or unknown publication run")
        require(hexadecimal(run["source_sha"], 40) and hexadecimal(run["contract_sha256"])
                and hexadecimal(run["manifest_sha256"]), "literal publication identity pins required")
        name(run["evidence_path"])
        if run["kind"] == "complete":
            require(run["source_sha"] == PRODUCER and run["phase"] not in phases, "unreviewed producer or duplicate complete phase")
            phases.add(run["phase"])
        ids.add(run["id"])
    require(any(run["kind"] == "complete" for run in value["runs"]), "partial-only catalog cannot claim a verified complete experiment")
    return value, sha(data)


def verify(*, repository=ROOT, catalog_path=CATALOG, timeout=1500):
    repository = Path(repository).resolve()
    declared, catalog_sha256 = catalog(repository, catalog_path)
    results, actual = [], 0
    for run in declared["runs"]:
        with tempfile.TemporaryDirectory(prefix="relational-publication-") as temporary:
            restored = Path(temporary) / "restored"
            manifest = unpack(repository / run["evidence_path"], restored, run["manifest_sha256"])
            replayed = (replay_complete(restored, run, repository=repository, timeout=timeout)
                        if run["kind"] == "complete" else replay_partial_negative(restored, run, repository=repository))
            if replayed["full_replay"] and replayed["verification"]["inference"]["physical_model_calls"] > 0:
                actual += 1
            results.append({**run, "archive_sha256": manifest["archive"]["sha256"], **replayed})
    require(actual > 0, "no complete artifact with actual model observations was independently replayed")
    return {"schema": SCHEMA, "verified": True, "catalog_sha256": catalog_sha256, "runs": results,
            "complete_replayed_runs": actual, "eval_covered": any(item["kind"] == "complete" and item["phase"] == "eval" for item in results),
            "new_model_calls": 0, "neural_forward_passes_reexecuted": False, "provider_execution_authenticated": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packaging = commands.add_parser("pack")
    inputs = packaging.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--zip", type=Path)
    inputs.add_argument("--directory", type=Path)
    packaging.add_argument("--outdir", type=Path, required=True)
    replay = commands.add_parser("verify")
    replay.add_argument("--catalog", default=CATALOG)
    replay.add_argument("--root", type=Path, default=ROOT)
    replay.add_argument("--timeout", type=int, default=1500)
    replay.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = (pack(args.outdir, archive=args.zip, directory=args.directory) if args.command == "pack"
                  else verify(repository=args.root, catalog_path=args.catalog, timeout=args.timeout))
    except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile, RuntimeError) as error:
        print(json.dumps({"schema": SCHEMA, "verified": False, "error": type(error).__name__ + ": " + str(error)}, sort_keys=True))
        return 1
    encoded = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.command == "verify" and args.output:
        args.output.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
