"""Pinned, bounded HF worker launcher; never creates or submits a provider Job.

Run inside the immutable image named by the frozen contract::

    python -u hf_idol_run.py COMMIT --contract-sha256 SHA256 --attempt-id ID \
        --outdir /tmp/idol-hf-out --seconds 9900

``seconds`` bounds bootstrap, dependency installation, CUDA qualification and
the experiment together. Shutdown/export reserves another 60 seconds for smoke
or 315 seconds for main. A completed worker in either phase may use its unused body
budget for final export, without extending that absolute wall limit. Failed or
interrupted runs retain their 45-second smoke or 300-second main final export cap. The provider timeout
must cover the body and shutdown reserve. OUT/experiment is
the child's fresh directory; OUT/launcher holds source/runtime/termination
receipts. Content-addressed parts use bounded hf_receipts frames; each checkpoint
index binds their exact file union. Collect at most 320 log lines per call and
poll at least once per 40 seconds during main execution. Larger payloads can
exceed the connector transport capacity even below its nominal 2,000-line cap::

    python hf_idol_run.py ingest FRAMES SAVED_LOG_1 SAVED_LOG_2
    python hf_idol_run.py assemble FRAMES RECOVERED --index FINAL_ARTIFACT_ID

Recovery catalogs precede bulk parts; the recover subcommand accepts an exact
catalog ID and repeated --file names, even if no final index was emitted.
The final ID comes from PRLM_IDOL_JOB_END. Missing parts remain errors. Neither
a partial checkpoint nor provider log retention proves experiment completion.
"""
from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request

IMAGE = "vllm/vllm-openai@sha256:8c9aaddfa6011b9651d06834d2fb90bdb9ab6ced4b420ec76925024eb12b22d0"
WASMTIME_VERSION = "51.0.0"
CONTRACT = "tasks/IDOL_HF_E2E_CONTRACT.json"
WORKER = "harness/idol_prlm_experiment.py"
SELF = "harness/hf_idol_run.py"
REQUIRED = {CONTRACT, WORKER, SELF, "harness/hf_receipts.py", "harness/cuda_driver_probe.py",
            "native/idol/select.id", "native/idol/select.wasm", "native/idol/SOURCE.json"}
MAX_SOURCE_FILE = 16 * 1024 * 1024
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_SOURCE_FILES = 1024
EXPORT_SECONDS = 45
MAIN_FINAL_EXPORT_SECONDS = 300
TERM_SECONDS = 10
KILL_SECONDS = 5
PART_BYTES = 512 * 1024
GROUP_RAW_BYTES = 8 * 1024 * 1024
TRANSPORT_PACE_SECONDS = 5
PACKAGES = ("torch", "transformers", "numpy", "vllm", "huggingface_hub", "wasmtime", "pyarrow")


class DeadlineExceeded(TimeoutError):
    pass


class StopRequested(BaseException):
    def __init__(self, signum):
        self.signum = signum


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def remaining(deadline):
    result = deadline - time.monotonic()
    if result <= 0:
        raise DeadlineExceeded("bounded worker deadline expired")
    return result


def fetch(url, limit, deadline):
    request = urllib.request.Request(url, headers={"User-Agent": "PRLM-Idol-pinned-worker"})
    with urllib.request.urlopen(request, timeout=min(30, remaining(deadline))) as response:
        data = response.read(limit + 1)
    remaining(deadline)
    if len(data) > limit:
        raise ValueError("source response exceeds its declared bound")
    return data


def source_member(name):
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError("invalid source path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("source path escapes checkout")
    return ((name.startswith("harness/") and name.endswith(".py"))
            or (name.startswith("tasks/") and name.endswith(".json"))
            or (name.startswith("native/idol/") and name in REQUIRED))


def checkout(source_sha, destination, contract_sha256, deadline, *, download=fetch,
             contract_path=CONTRACT, required=None, workers=1):
    """Fetch only bounded source/native inputs, verifying each Git blob identity."""
    if not re.fullmatch(r"[0-9a-f]{40}", source_sha) or not re.fullmatch(r"[0-9a-f]{64}", contract_sha256):
        raise ValueError("immutable source SHA and exact contract SHA256 required")
    required = REQUIRED if required is None else frozenset(required)
    if contract_path not in required or not source_member(contract_path) or type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("bounded source closure and worker count required")
    tree = json.loads(download("https://api.github.com/repos/clpi/deterministic-llms/git/trees/"
                               + source_sha + "?recursive=1", 8 * 1024 * 1024, deadline))
    if tree.get("truncated") or not isinstance(tree.get("tree"), list):
        raise ValueError("complete Git tree required")
    selected = {}
    for entry in tree["tree"]:
        name = entry.get("path")
        if not source_member(name) or entry.get("type") == "tree":
            continue
        if (entry.get("type") != "blob" or entry.get("mode") not in ("100644", "100755")
                or not re.fullmatch(r"[0-9a-f]{40}", entry.get("sha", ""))):
            raise ValueError("only regular, Git-pinned source files are admitted")
        if name in selected:
            raise ValueError("duplicate source path")
        selected[name] = entry
    if not required <= selected.keys() or len(selected) > MAX_SOURCE_FILES:
        raise ValueError("required worker/native closure is absent or oversized")
    if (any(type(entry.get("size")) is not int or not 0 <= entry["size"] <= MAX_SOURCE_FILE
            for entry in selected.values()) or sum(entry["size"] for entry in selected.values()) > MAX_SOURCE_BYTES):
        raise ValueError("source closure exceeds its declared byte bound")
    root, files, total = Path(destination), {}, 0
    root.mkdir(parents=True, exist_ok=True)
    def read_blob(item):
        name, entry = item
        data = download("https://raw.githubusercontent.com/clpi/deterministic-llms/"
                        + source_sha + "/" + name, MAX_SOURCE_FILE, deadline)
        if len(data) != entry["size"]:
            raise ValueError("source Git blob size differs: " + name)
        return name, entry, data
    # Only downloads run concurrently; identities, cumulative bounds, and writes
    # are checked in deterministic path order before a source receipt is issued.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        downloaded = list(executor.map(read_blob, sorted(selected.items())))
    for name, entry, data in downloaded:
        remaining(deadline)
        total += len(data)
        if len(data) > MAX_SOURCE_FILE or total > MAX_SOURCE_BYTES:
            raise ValueError("source closure exceeds its byte bound")
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != entry["sha"] or entry.get("size", len(data)) != len(data):
            raise ValueError("source Git blob identity differs: " + name)
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        files[name] = {"sha256": sha(data), "bytes": len(data), "git_blob": blob}
    if files[contract_path]["sha256"] != contract_sha256:
        raise ValueError("frozen experiment contract differs")
    manifest = {"schema": "prlm.idol-hf.source.v1", "source_sha": source_sha,
                "git_tree": tree.get("sha"), "contract_sha256": contract_sha256, "files": files}
    atomic_json(root / "SOURCE_MANIFEST.json", manifest)
    return manifest


def runtime_dependencies(contract):
    runtime = contract.get("runtime", {})
    if runtime.get("image") != IMAGE:
        raise ValueError("contract must pin the previously qualified immutable image")
    dependencies = runtime.get("dependencies")
    if (not isinstance(dependencies, dict) or dependencies.get("wasmtime") != WASMTIME_VERSION
            or not set(dependencies) <= {"wasmtime", "pyarrow"}
            or any(not isinstance(v, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", v)
                   for v in dependencies.values())):
        raise ValueError("exact tested wasmtime and optional pyarrow versions required")
    return dependencies


def clean_environment(environment, cache):
    """Use anonymous model downloads and an isolated credential lookup location."""
    result = dict(environment)
    removed = []
    for name in list(result):
        if ((name.startswith("HF_") or name.startswith("HUGGINGFACE") or name.startswith("HUGGING_FACE"))
                and ("TOKEN" in name or name in {"HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"})):
            removed.append(name)
            del result[name]
    result.update(HF_HOME=str(cache), HF_TOKEN_PATH=str(Path(cache) / "no-token"),
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                  PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                  VLLM_WORKER_MULTIPROC_METHOD="spawn")
    result.pop("PYTHONPATH", None)
    return result, sorted(removed)


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def installed_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def stop_group(process):
    """Terminate descendants even when the process-group leader already exited."""
    if process is None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=TERM_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=KILL_SECONDS)


def run_bounded(command, *, cwd, env, log, deadline):
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=remaining(deadline))
    finally:
        stop_group(process)


def snapshot(output, destination, *, final, deadline):
    """Copy immutable file versions and use SQLite's backup for active journals.

    A live checkpoint is recovery material, not a multi-file transactional cut.
    Final scientific validation must independently check the worker's receipts.
    """
    output, destination = Path(output), Path(destination)
    retained, skipped = {}, []
    for path in sorted(output.rglob("*")):
        remaining(deadline)
        name = path.relative_to(output).as_posix()
        if path.is_symlink():
            raise ValueError("output contains a symbolic link")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("output contains a nonregular file")
        if path.name.endswith((".tmp", ".lock", "-wal", "-shm")) or (not final and name == "launcher/WORKER.log"):
            skipped.append(name)
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source:
            is_sqlite = source.read(16) == b"SQLite format 3\0"
        if is_sqlite:
            source_db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
            backup = sqlite3.connect(target)
            try:
                source_db.backup(backup, pages=128, sleep=0.02,
                                 progress=lambda *_: remaining(deadline))
            finally:
                backup.close()
                source_db.close()
        else:
            # Atomic replacements remain readable through the open descriptor.
            with path.open("rb") as source, target.open("wb") as copied:
                before = os.fstat(source.fileno())
                shutil.copyfileobj(source, copied, 1024 * 1024)
                after = os.fstat(source.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                target.unlink()
                skipped.append(name)
                continue
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        retained[name] = {"sha256": digest, "bytes": target.stat().st_size, "sqlite_backup": is_sqlite}
    return retained, skipped


@contextlib.contextmanager
def alarm(seconds):
    def expired(*_):
        raise DeadlineExceeded("bounded operation exceeded its deadline")
    previous = signal.signal(signal.SIGALRM, expired)
    started = time.monotonic()
    old_timer = signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if old_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, max(0.001, old_timer[0] - (time.monotonic() - started)))


def transport_scope(receipt):
    return {key: receipt[key] for key in ("source_sha", "contract_sha256", "attempt_id", "phase")}


def _pace(cache, deadline):
    pause = TRANSPORT_PACE_SECONDS * cache.get("pace_multiplier", 1) - (time.monotonic() - cache.get("last_emit", 0))
    if pause > 0:
        if pause >= remaining(deadline):
            raise DeadlineExceeded("checkpoint transport reached its bounded deadline")
        time.sleep(pause)


def _emit_parts(directory, parts, emitter, scope, cache, stream, deadline):
    """Pack compressible parts together; split before printing an oversized frame."""
    if not parts:
        return
    remaining(deadline)
    atomic_json(directory / "PARTS.json", {"schema": "prlm.idol-hf.parts.v1", **scope,
        "parts": {digest: {"bytes": size} for digest, size in parts}})
    buffer = io.StringIO()
    try:
        manifest = emitter.emit_artifact(directory, files=["PARTS.json"] + ["parts/" + digest + ".bin" for digest, _ in parts],
                                          stream=buffer, max_lines=80, chunk_bytes=9 * 1024)
    except emitter.ReceiptError:
        if len(parts) == 1:
            raise
        middle = len(parts) // 2
        _emit_parts(directory, parts[:middle], emitter, scope, cache, stream, deadline)
        _emit_parts(directory, parts[middle:], emitter, scope, cache, stream, deadline)
        return
    _pace(cache, deadline)
    stream.write(buffer.getvalue())
    stream.flush()
    cache["last_emit"] = time.monotonic()
    for digest, size in parts:
        cache["parts"][digest] = {"artifact_id": manifest["id"], "bytes": size}



def _emit_recovery_catalog(directory, emitter, scope, sequence, final, files, cache, stream, deadline, *, small=True):
    """Publish exact file commitments before any bulk transfer.

    This is a recovery projection, not a complete checkpoint or worker verdict.
    Large catalogs are split into bounded batches; the legacy final index is
    still authoritative for complete reconstruction.
    """
    if not files:
        return
    remaining(deadline)
    record = {"schema": "prlm.idol-hf.recovery.v1", **scope, "sequence": sequence,
              "final_snapshot": final, "files": files,
              "scope_complete": False, "independent_scientific_validation_required": True}
    atomic_json(directory / "RECOVERY.json", record)
    buffer = io.StringIO()
    try:
        emitter.emit_artifact(directory, files=["RECOVERY.json"], stream=buffer,
                              max_lines=80, chunk_bytes=9 * 1024)
    except emitter.ReceiptError:
        if len(files) == 1:
            # An unusually large single-file catalog may still be represented
            # by the ordinary index. Never silently call this file recoverable.
            stream.write("PRLM_IDOL_RECOVERY_CATALOG_SKIPPED " + json.dumps(
                {"sequence": sequence, "file": next(iter(files)), "reason": "frame-bound"},
                sort_keys=True) + "\n")
            stream.flush()
            return
        entries = list(files.items())
        middle = len(entries) // 2
        for batch in (entries[:middle], entries[middle:]):
            _emit_recovery_catalog(directory, emitter, scope, sequence, final, dict(batch),
                                   cache, stream, deadline, small=False)
        return
    encoded = buffer.getvalue()
    # A single short metadata frame is allowed adjacent to a bulk frame. It
    # adds at most 16 lines to a collector's 320-line overlap window without
    # consuming a 5/15-second bulk pacing slot. Split catalogs are paced.
    paced = not small or len(encoded.splitlines()) > 16
    if paced:
        _pace(cache, deadline)
    remaining(deadline)
    stream.write(encoded)
    stream.flush()
    if paced:
        cache["last_emit"] = time.monotonic()


def _completed_worker(receipt):
    return (receipt.get("phase") in ("smoke", "main") and receipt.get("status") == "CHILD_COMPLETED"
            and receipt.get("scope_complete") is True
            and type(receipt.get("child_exit_code")) is int and receipt["child_exit_code"] == 0
            and type(receipt.get("launcher_exit_code")) is int and receipt["launcher_exit_code"] == 0)


def export_checkpoint(output, emitter, receipt, sequence, *, final=False, stream=None, deadline=None, cache=None,
                      allow_success_headroom=False, priority_paths=()):
    """Emit reusable parts and an index binding every file of this exact snapshot.

    A final index alone is insufficient: the collector requires every referenced
    part and verifies each original file's complete bytes. No trace or Journal
    is omitted to make a large experiment fit a single provider log tail.
    """
    allowance = MAIN_FINAL_EXPORT_SECONDS if final and receipt["phase"] == "main" else EXPORT_SECONDS
    if type(allow_success_headroom) is not bool:
        raise ValueError("explicit Boolean success-headroom mode required")
    if allow_success_headroom:
        if (not final or not _completed_worker(receipt) or type(deadline) not in (int, float)
                or not math.isfinite(deadline)):
            raise ValueError("completed worker final export and finite absolute deadline required for headroom")
        # run() supplies its original absolute launcher deadline. An ordinary
        # deadline argument alone never bypasses the short checkpoint caps.
    else:
        deadline = min(time.monotonic() + allowance, deadline if deadline is not None else float("inf"))
    cache = {"parts": {}} if cache is None else cache
    # The observed connector carries a bounded 320-line (~4 MiB) tail, while
    # requesting its nominal 2,000-line maximum can close the transport. Main
    # frames are spaced 15 seconds apart so a collector has a full minute of
    # overlap. Smoke keeps the original five-second pace; routine checkpoints
    # and failed/interrupted smoke exports retain their shorter cap.
    cache["pace_multiplier"] = 3 if receipt["phase"] == "main" else 1
    stream = sys.stdout if stream is None else stream
    with alarm(remaining(deadline)), tempfile.TemporaryDirectory(prefix="idol-hf-export-") as directory:
        stage = Path(directory)
        snapshot_root, transport_root = stage / "snapshot", stage / "transport"
        snapshot_root.mkdir()
        (transport_root / "parts").mkdir(parents=True)
        files, skipped = snapshot(output, snapshot_root, final=final, deadline=deadline)
        pending_all, referenced = [], set()
        priority = {name: i for i, name in enumerate(priority_paths)}
        ordered = sorted(files, key=lambda name: (priority.get(name, len(priority)), files[name]["bytes"], name))
        for name in ordered:
            record = files[name]
            record["parts"] = []
            with (snapshot_root / name).open("rb") as source:
                while True:
                    remaining(deadline)
                    data = source.read(PART_BYTES)
                    if not data:
                        break
                    digest = sha(data)
                    record["parts"].append(digest)
                    if digest in referenced:
                        continue
                    referenced.add(digest)
                    if digest in cache["parts"]:
                        continue
                    (transport_root / "parts" / (digest + ".bin")).write_bytes(data)
                    pending_all.append((digest, len(data)))
        # Commit to the exact snapshot's ordered file parts before transport.
        # A later timeout can no longer hide the meaning of emitted bytes.
        scope = transport_scope(receipt)
        _emit_recovery_catalog(transport_root, emitter, scope, sequence, final, files,
                               cache, stream, deadline)
        pending, pending_bytes = [], 0
        for part in pending_all:
            pending.append(part)
            pending_bytes += part[1]
            if pending_bytes >= GROUP_RAW_BYTES:
                _emit_parts(transport_root, pending, emitter, scope, cache, stream, deadline)
                pending, pending_bytes = [], 0
        _emit_parts(transport_root, pending, emitter, scope, cache, stream, deadline)
        checkpoint = {"schema": "prlm.idol-hf.checkpoint.v1", "source_sha": receipt["source_sha"],
                      "contract_sha256": receipt["contract_sha256"], "attempt_id": receipt["attempt_id"],
                      "sequence": sequence, "phase": receipt["phase"], "final": final, "files": files, "skipped": skipped,
                      "child_exit_code": receipt.get("child_exit_code"),
                      "parts": {digest: cache["parts"][digest] for digest in sorted(referenced)},
                      "empirical_completeness_requires_independent_validation": True}
        atomic_json(transport_root / "INDEX.json", checkpoint)
        _pace(cache, deadline)
        manifest = emitter.emit_artifact(transport_root, files=["INDEX.json"], stream=stream,
                                         max_lines=1900, chunk_bytes=9 * 1024)
        cache["last_emit"] = time.monotonic()
        return manifest


def ingest_frames(log, destination):
    """Retain complete independently decoded bundles from overlapping log tails."""
    import hf_receipts as emitter
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    current, added = None, []
    for line in emitter._logical_lines(emitter._lines(log, emitter.MAX_LOG_BYTES)):
        if line.startswith(emitter.BEGIN):
            current = [line]
        elif current is not None:
            current.append(line)
            if not line.startswith(emitter.END):
                continue
            identity = line[len(emitter.END):]
            if not re.fullmatch(r"[0-9a-f]{64}", identity):
                raise ValueError("invalid artifact identity")
            target = destination / identity
            if not target.exists():
                emitter.decode_artifact(io.StringIO("\n".join(current) + "\n"), target)
                added.append(identity)
            elif target.is_symlink() or not target.is_dir():
                raise ValueError("unsafe retained frame")
            current = None
    return added


def _verified_frame(directory):
    import hf_receipts as emitter
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", directory.name):
        raise ValueError("unsafe retained artifact")
    # Recreate its deterministic envelope, so changing both stored metadata and
    # payload hashes cannot retain the originally emitted artifact identity.
    manifest = emitter.emit_artifact(directory, stream=io.StringIO())
    if manifest["id"] != directory.name:
        raise ValueError("retained artifact bytes changed")
    return directory


def assemble_frames(frames, destination, *, index_id=None, allow_partial=False):
    """Restore one exact snapshot; absent or mixed parts cannot become complete."""
    import hf_receipts as emitter
    frames, destination = Path(frames), Path(destination)
    if destination.exists():
        raise ValueError("fresh reconstruction directory required")
    if index_id is None:
        candidates = []
        for path in frames.iterdir():
            if path.is_dir() and (path / "INDEX.json").is_file():
                _verified_frame(path)
                record = json.loads((path / "INDEX.json").read_text())
                if record.get("final") or allow_partial:
                    candidates.append((record.get("sequence", -1), path.name, record))
        if not candidates:
            raise ValueError("no qualifying checkpoint index")
        scopes = {json.dumps(transport_scope(record), sort_keys=True) for _, _, record in candidates}
        if len(scopes) != 1:
            raise ValueError("mixed experiment attempts require an explicit index")
        _, index_id, index = max(candidates)
    else:
        if not re.fullmatch(r"[0-9a-f]{64}", index_id):
            raise ValueError("exact index artifact identity required")
        directory = _verified_frame(frames / index_id)
        index = json.loads((directory / "INDEX.json").read_text())
    if (index.get("schema") != "prlm.idol-hf.checkpoint.v1" or type(index.get("final")) is not bool
            or not index["final"] and not allow_partial):
        raise ValueError("complete terminal checkpoint required")
    scope, verified = transport_scope(index), {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".idol-hf-restore-", dir=destination.parent) as directory:
        stage = Path(directory) / "restored"
        stage.mkdir()
        for name, record in index["files"].items():
            target = stage / emitter._name(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, length = hashlib.sha256(), 0
            with target.open("wb") as output:
                for part_sha in record["parts"]:
                    if not isinstance(part_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", part_sha):
                        raise ValueError("invalid byte-part identity")
                    part = index["parts"][part_sha]
                    artifact_id = part["artifact_id"]
                    if not isinstance(artifact_id, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact_id):
                        raise ValueError("invalid part-bundle identity")
                    if artifact_id not in verified:
                        bundle = _verified_frame(frames / artifact_id)
                        metadata = json.loads((bundle / "PARTS.json").read_text())
                        if metadata.get("schema") != "prlm.idol-hf.parts.v1" or transport_scope(metadata) != scope:
                            raise ValueError("byte parts belong to another experiment")
                        verified[artifact_id] = metadata
                    metadata = verified[artifact_id]
                    data = (frames / artifact_id / "parts" / (part_sha + ".bin")).read_bytes()
                    if (sha(data) != part_sha or len(data) != part["bytes"]
                            or metadata["parts"].get(part_sha) != {"bytes": len(data)}):
                        raise ValueError("byte-part identity or size differs")
                    output.write(data)
                    digest.update(data)
                    length += len(data)
            if length != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError("reconstructed file differs from checkpoint")
        atomic_json(stage / "TRANSPORT.json", index)
        os.rename(stage, destination)
    return {"index_artifact_id": index_id, **scope, "final": index["final"], "files": len(index["files"]),
            "parts": len(index["parts"]), "independent_scientific_validation_required": True}



def recover_files(frames, destination, *, catalog_id, names):
    """Recover selected original files without implying any completed experiment.

    The caller pins one catalog and names the requested files. A same-scope
    part may come from any retained bundle, including an interrupted export.
    Every selected file must match its exact ordered parts, size and digest;
    missing data refuses the entire requested recovery without publishing it.
    """
    import hf_receipts as emitter
    frames, destination = Path(frames), Path(destination)
    if destination.exists():
        raise ValueError("fresh reconstruction directory required")
    if not isinstance(catalog_id, str) or not re.fullmatch(r"[0-9a-f]{64}", catalog_id):
        raise ValueError("exact recovery catalog identity required")
    directory = _verified_frame(frames / catalog_id)
    catalog = json.loads((directory / "RECOVERY.json").read_text())
    if (catalog.get("schema") != "prlm.idol-hf.recovery.v1"
            or catalog.get("scope_complete") is not False
            or catalog.get("independent_scientific_validation_required") is not True
            or type(catalog.get("final_snapshot")) is not bool
            or type(catalog.get("sequence")) is not int or catalog["sequence"] < 0
            or not isinstance(catalog.get("files"), dict)):
        raise ValueError("invalid recovery catalog")
    scope = transport_scope(catalog)
    if (not re.fullmatch(r"[0-9a-f]{40}", scope["source_sha"])
            or not re.fullmatch(r"[0-9a-f]{64}", scope["contract_sha256"])
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", scope["attempt_id"])
            or scope["phase"] not in ("main", "smoke")):
        raise ValueError("invalid recovery scope")
    names = list(names)
    if not names or len(names) != len(set(names)):
        raise ValueError("nonempty distinct recovery files required")
    requested, needed = {}, set()
    for name in names:
        safe = emitter._name(name)
        if name not in catalog["files"]:
            raise ValueError("file not committed by this recovery catalog: " + name)
        record = catalog["files"][name]
        if (not isinstance(record, dict) or type(record.get("bytes")) is not int or record["bytes"] < 0
                or not isinstance(record.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                or not isinstance(record.get("parts"), list)
                or any(not isinstance(p, str) or not re.fullmatch(r"[0-9a-f]{64}", p) for p in record["parts"])):
            raise ValueError("invalid recovery file commitment")
        requested[safe] = record
        needed.update(record["parts"])
    available = {}
    for candidate in sorted(frames.iterdir()):
        if needed.issubset(available):
            break
        meta_path = candidate / "PARTS.json"
        if candidate.is_symlink() or not meta_path.is_file() or meta_path.is_symlink():
            continue
        metadata = json.loads(meta_path.read_text())
        if metadata.get("schema") != "prlm.idol-hf.parts.v1" or transport_scope(metadata) != scope:
            continue
        matches = needed.intersection(metadata["parts"]).difference(available)
        if not matches:
            continue
        bundle = _verified_frame(candidate)
        for digest in sorted(matches):
            part = bundle / "parts" / (digest + ".bin")
            data = part.read_bytes()
            if (not 0 < len(data) <= PART_BYTES or sha(data) != digest
                    or metadata["parts"][digest] != {"bytes": len(data)}):
                raise ValueError("recovery part identity or size differs")
            available[digest] = part
    missing = needed.difference(available)
    if missing:
        raise ValueError("missing recovery parts: " + ", ".join(sorted(missing)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".idol-hf-recovery-", dir=destination.parent) as directory:
        stage = Path(directory) / "restored"
        stage.mkdir()
        for name, record in requested.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, length = hashlib.sha256(), 0
            with target.open("wb") as output:
                for part_sha in record["parts"]:
                    data = available[part_sha].read_bytes()
                    if sha(data) != part_sha:
                        raise ValueError("recovery part changed after verification")
                    output.write(data)
                    digest.update(data)
                    length += len(data)
            if length != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError("recovered file differs from catalog")
        os.rename(stage, destination)
    return {"catalog_artifact_id": catalog_id, **scope, "sequence": catalog["sequence"],
            "files": sorted(names), "scope_complete": False,
            "independent_scientific_validation_required": True}


def worker_completion(output, contract_sha256, phase):
    path = Path(output) / "experiment/RUN.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("worker completion receipt is absent")
    record = json.loads(path.read_text())
    if (record.get("schema") != "prlm.idol-hf.run.v1" or record.get("completed") is not True
            or record.get("controls_completed") is not True or record.get("contract_sha256") != contract_sha256
            or record.get("phase") != phase or type(record.get("expected_runs")) is not int
            or record["expected_runs"] <= 0 or type(record.get("completed_runs")) is not int
            or record["completed_runs"] != record["expected_runs"]):
        raise ValueError("worker exit does not establish the frozen phase's completeness")
    return {"path": "experiment/RUN.json", "sha256": sha(path.read_bytes()),
            "expected_runs": record["expected_runs"], "completed_runs": record["completed_runs"],
            "controls_completed": True, "independent_scientific_validation_required": True}


def run(args, *, contract_path=CONTRACT, worker_path=WORKER, self_path=SELF,
        checkout_fn=None, completion_fn=None, command_fn=None, recovery_priority=()):
    started = time.monotonic()
    deadline = started + args.seconds
    shutdown_reserve = TERM_SECONDS + KILL_SECONDS + (MAIN_FINAL_EXPORT_SECONDS if args.phase == "main" else EXPORT_SECONDS)
    absolute_deadline = deadline + shutdown_reserve
    output = Path(args.outdir).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("fresh output directory required")
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "launcher"
    meta.mkdir()
    source = Path(tempfile.mkdtemp(prefix="idol-hf-source-"))
    cache = Path(tempfile.mkdtemp(prefix="idol-hf-cache-"))
    environment, removed = clean_environment(os.environ, cache)
    os.environ.clear()
    os.environ.update(environment)
    receipt = {"schema": "prlm.idol-hf.job.v1", "source_sha": args.source_sha,
               "contract_sha256": args.contract_sha256, "attempt_id": args.attempt_id,
               "phase": args.phase,
               "declared_image": IMAGE, "provider_image_independently_verified": False,
               "seconds": args.seconds, "shutdown_export_allowance_seconds": shutdown_reserve,
               "total_wall_seconds_limit": args.seconds + shutdown_reserve,
               "credentials_removed_names": removed, "credentials_injected": False,
               "child_exit_code": None, "status": "STARTING", "scope_complete": False,
               "artifact_export_complete": False}
    atomic_json(meta / "JOB_RECEIPT.json", receipt)
    emitter, child, log, sequence, result = None, None, None, 0, 1
    transport_cache = {"parts": {}}
    old_handlers = {}
    def stop(signum, _):
        raise StopRequested(signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        old_handlers[signum] = signal.signal(signum, stop)
    try:
        with alarm(remaining(deadline)):
            manifest = (checkout_fn or checkout)(args.source_sha, source, args.contract_sha256, deadline)
            if manifest["files"][SELF]["sha256"] != sha(Path(__file__).read_bytes()):
                raise ValueError("launcher bytes do not match the immutable source commit")
            # Adapter entry points must themselves be present in the pinned
            # closure; their bootstrap command independently binds those bytes.
            if self_path not in manifest["files"]:
                raise ValueError("launcher adapter is absent from the immutable source closure")
            atomic_json(meta / "SOURCE.json", manifest)
            contract = json.loads((source / contract_path).read_text())
            dependencies = runtime_dependencies(contract)
            atomic_json(meta / "CONTRACT.json", contract)
            emitter = load_file(source / "harness/hf_receipts.py", "_idol_receipts")
            with (meta / "INSTALL.log").open("wb") as install_log:
                for package, version in sorted(dependencies.items()):
                    if installed_versions()[package] == version:
                        continue
                    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                               "--no-input", "--no-deps", "--only-binary=:all:", package + "==" + version]
                    if run_bounded(command, cwd=source, env=environment, log=install_log, deadline=deadline):
                        raise RuntimeError("pinned runtime dependency installation failed")
            versions = installed_versions()
            if any(versions[name] != version for name, version in dependencies.items()):
                raise RuntimeError("installed dependency identity differs from frozen contract")
            probe = load_file(source / "harness/cuda_driver_probe.py", "_idol_cuda_probe").diagnose(True, 30)
            atomic_json(meta / "CUDA_DRIVER_PROBE.json", probe)
            if probe["host_first_working"]:
                environment.update(probe["host_first"]["environment_change"])
            elif not probe["default_working"]:
                raise RuntimeError("no qualified CUDA environment; no model work admitted")
            atomic_json(meta / "RUNTIME.json", {"python": sys.version, "packages": versions,
                "declared_image": IMAGE, "provider_image_independently_verified": False,
                "cuda_environment": {name: environment.get(name) for name in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")}})
            child_seconds = max(1, int(remaining(deadline)))
            command = ([sys.executable, "-u", str(source / worker_path), "--outdir", str(output / "experiment"),
                       "--contract", str(source / contract_path), "--seconds", str(child_seconds), "--phase", args.phase]
                       if command_fn is None else command_fn(source, output, child_seconds, args))
            log = (meta / "WORKER.log").open("wb")
            receipt.update(status="RUNNING", child_command=command, child_seconds=child_seconds)
            atomic_json(meta / "JOB_RECEIPT.json", receipt)
            child = subprocess.Popen(command, cwd=source, env=environment, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            next_export = time.monotonic() + args.export_every_seconds
            while child.poll() is None:
                try:
                    child.wait(timeout=min(1, remaining(deadline)))
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() >= next_export and child.poll() is None:
                    sequence += 1
                    try:
                        artifact = export_checkpoint(output, emitter, receipt, sequence, deadline=deadline, cache=transport_cache,
                                                     priority_paths=recovery_priority)
                        print("PRLM_IDOL_CHECKPOINT " + json.dumps({"sequence": sequence, "id": artifact["id"]}), flush=True)
                    except Exception as exc:
                        atomic_json(meta / "CHECKPOINT_ERROR.json", {"sequence": sequence, "error_type": type(exc).__name__,
                                                                    "message": str(exc)})
                    next_export = time.monotonic() + args.export_every_seconds
            receipt["child_exit_code"] = child.returncode
            # CPython reports signal termination as the negative signal number.
            result = child.returncode if child.returncode >= 0 else 128 + abs(child.returncode)
            receipt["status"] = "CHILD_COMPLETED" if result == 0 else "CHILD_FAILED"
            if result == 0:
                receipt["completion"] = (completion_fn or worker_completion)(output, args.contract_sha256, args.phase)
                receipt["scope_complete"] = True
    except (Exception, StopRequested) as exc:
        result = 128 + exc.signum if isinstance(exc, StopRequested) else (124 if isinstance(exc, DeadlineExceeded) else 1)
        receipt.update(status="INTERRUPTED" if isinstance(exc, StopRequested) else "FAILED",
                       failure={"type": type(exc).__name__, "message": str(exc)})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum in old_handlers:
            signal.signal(signum, signal.SIG_IGN)
        stop_group(child)
        if log is not None:
            log.close()
        receipt.update(launcher_exit_code=result, wall_seconds=time.monotonic() - started)
        if child is not None and receipt["child_exit_code"] is None:
            receipt["child_exit_code"] = child.returncode
        export_started = time.monotonic()
        completed_worker = _completed_worker(receipt)
        export_allowance = MAIN_FINAL_EXPORT_SECONDS if args.phase == "main" else EXPORT_SECONDS
        export_deadline = absolute_deadline if completed_worker else min(export_started + export_allowance, absolute_deadline)
        receipt["final_export_budget"] = {
            "qualified_completed_main": completed_worker and args.phase == "main",
            "qualified_completed_worker": completed_worker,
            "started_at_wall_seconds": round(export_started - started, 6),
            "deadline_at_wall_seconds": round(export_deadline - started, 6),   # monotonic floats: exact to the microsecond
            "available_seconds": max(0, round(export_deadline - export_started, 6)),
            "unused_body_headroom_admitted": completed_worker and export_deadline > export_started + export_allowance}
        receipt["artifact_export_status"] = "in_progress"
        atomic_json(meta / "JOB_RECEIPT.json", receipt)
        if emitter is not None:
            try:
                if completed_worker:
                    # A long successful drain must remain cancelable. Cleanup
                    # after a failed/interrupted worker keeps its existing cap.
                    for signum in old_handlers:
                        signal.signal(signum, stop)
                artifact = export_checkpoint(output, emitter, receipt, sequence + 1, final=True, cache=transport_cache,
                                             deadline=export_deadline, allow_success_headroom=completed_worker,
                                             priority_paths=recovery_priority)
                receipt.update(artifact_export_complete=True, artifact_id=artifact["id"], artifact_export_status="succeeded")
            except (Exception, StopRequested) as exc:
                receipt["export_failure"] = {"type": type(exc).__name__, "message": str(exc)}
                receipt["artifact_export_status"] = "failed"
                if isinstance(exc, StopRequested):
                    result = 128 + exc.signum
                    receipt["status"] = "INTERRUPTED"
                else:
                    result = result or 1
            finally:
                for signum in old_handlers:
                    signal.signal(signum, signal.SIG_IGN)
        else:
            receipt["export_failure"] = {"type": "Unavailable", "message": "qualified artifact encoder unavailable"}
            receipt["artifact_export_status"] = "unavailable"
            result = result or 1
        receipt["launcher_exit_code"] = result
        receipt["wall_seconds"] = time.monotonic() - started
        atomic_json(meta / "JOB_RECEIPT.json", receipt)
        print("PRLM_IDOL_JOB_END " + json.dumps(receipt, sort_keys=True), flush=True)
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "ingest":
        parser = argparse.ArgumentParser(description="Collect complete hashed parts from overlapping provider log tails")
        parser.add_argument("frames", type=Path)
        parser.add_argument("logs", type=Path, nargs="+")
        args = parser.parse_args(argv[1:])
        print(json.dumps({"added": [identity for log in args.logs for identity in ingest_frames(log, args.frames)]}, sort_keys=True))
        return 0
    if argv and argv[0] == "recover":
        parser = argparse.ArgumentParser(description="Recover exact selected files from one catalog, never a completion claim")
        parser.add_argument("frames", type=Path)
        parser.add_argument("destination", type=Path)
        parser.add_argument("--catalog", required=True)
        parser.add_argument("--file", action="append", required=True)
        args = parser.parse_args(argv[1:])
        print(json.dumps(recover_files(args.frames, args.destination, catalog_id=args.catalog,
                                       names=args.file), sort_keys=True))
        return 0
    if argv and argv[0] == "assemble":
        parser = argparse.ArgumentParser(description="Reconstruct one exact file union from its checked index and parts")
        parser.add_argument("frames", type=Path)
        parser.add_argument("destination", type=Path)
        parser.add_argument("--index")
        parser.add_argument("--allow-partial", action="store_true")
        args = parser.parse_args(argv[1:])
        print(json.dumps(assemble_frames(args.frames, args.destination, index_id=args.index,
                                        allow_partial=args.allow_partial), sort_keys=True))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_sha")
    parser.add_argument("--contract-sha256", required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--phase", choices=("smoke", "main"), default="main")
    parser.add_argument("--export-every-seconds", type=int, default=60)
    args = parser.parse_args(argv)
    if (not re.fullmatch(r"[0-9a-f]{40}", args.source_sha)
            or not re.fullmatch(r"[0-9a-f]{64}", args.contract_sha256)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.attempt_id)
            or not 1 <= args.seconds <= (10185 if args.phase == "main" else 840)
            or not 30 <= args.export_every_seconds <= 600
            or not args.outdir.is_absolute()):
        parser.error("immutable pins, bounded attempt/runtime and absolute output directory required")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
