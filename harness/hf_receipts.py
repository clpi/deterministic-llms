"""Bounded Hugging Face job receipts and a conservative compute budget ledger.

The Jobs connector can retrieve the last 2,000 log lines, even after a job ends.
Emit a complete, compressed receipt as the final stdout block; do not depend on
an ephemeral job filesystem or on a token having repository-write permission.

    python harness/hf_receipts.py encode OUTDIR > receipt.log
    python harness/hf_receipts.py decode receipt.log NEW_DIRECTORY
    python harness/hf_receipts.py budget ledger.json reserve smoke --rate 2.50 --timeout 20m
    python harness/hf_receipts.py budget ledger.json bind smoke RETURNED_JOB_ID
    python harness/hf_receipts.py budget ledger.json settle smoke --actual 0.42

Only measured charges should settle a reservation. A terminal provider receipt
may tighten a hardware-only upper bound without pretending it is an actual bill.
A job's ceiling remains reserved while queued/running. The cap is
USD 30 across all reservations, not USD 30 per job. Rates are explicit inputs:
the caller must verify the current provider price before reserving/submitting.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from datetime import datetime
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile

PROTOCOL = "prlm.hf.artifact.v1"
BEGIN = "PRLM_ARTIFACT_BEGIN "
CHUNK = "PRLM_ARTIFACT_CHUNK "
END = "PRLM_ARTIFACT_END "
MAX_LINES = 1900                 # leaves room in the connector's 2,000-line tail
PROVIDER_LINE_BYTES = 16 * 1024  # observed Jobs physical stdout fragment limit
CHUNK_BYTES = 9 * 1024           # ~12 KiB base64 plus marker, safely below it
MAX_BYTES = 256 * 1024 * 1024
MAX_COMPRESSED_BYTES = 64 * 1024 * 1024
MAX_EMIT_COMPRESSED_BYTES = 16 * 1024 * 1024  # fits default chunks plus largest manifest
MAX_LOG_BYTES = 128 * 1024 * 1024
MAX_FILES = 4096
MAX_MANIFEST_BYTES = 512 * 1024
MAX_CAP_USD = Decimal("30.00")
SHA = re.compile(r"^[0-9a-f]{64}$")


class ReceiptError(ValueError):
    """The receipt is incomplete, corrupt, unsafe, or exceeds its limits."""


def _name(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ReceiptError("invalid artifact path")
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in ("", ".", "..") for x in name.split("/")):
        raise ReceiptError("artifact paths must be relative and normalized")
    if p.as_posix() != name or len(name.encode("utf-8")) > 4096:
        raise ReceiptError("invalid artifact path")
    return name


class _HashReader:
    def __init__(self, stream):
        self.stream, self.hash, self.size = stream, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.stream.read(size)
        self.hash.update(b)
        self.size += len(b)
        return b


class _BoundedReader:
    def __init__(self, stream, limit):
        self.stream, self.limit, self.count = stream, limit, 0

    def read(self, size=-1):
        if size < 0:
            size = self.limit - self.count + 1
        b = self.stream.read(min(size, self.limit - self.count + 1))
        self.count += len(b)
        if self.count > self.limit:
            raise ReceiptError("decompressed archive exceeds limit")
        return b


def _sources(root, files):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ReceiptError("artifact root is not a directory")
    chosen = sorted(root.rglob("*") if files is None else (root / x for x in files))
    seen, out = set(), []
    for p in chosen:
        try:
            name = _name(p.relative_to(root).as_posix())
        except ValueError as e:
            raise ReceiptError("artifact file escapes root") from e
        # Reject links rather than silently packaging their external targets.
        parts = PurePosixPath(name).parts
        if any(root.joinpath(*parts[:i]).is_symlink() for i in range(1, len(parts) + 1)):
            raise ReceiptError("symbolic links cannot be included in a receipt")
        if p.is_dir() and files is None:
            continue
        if not p.is_file():
            raise ReceiptError("artifact contains a non-regular file")
        if name in seen:
            raise ReceiptError("duplicate artifact path")
        seen.add(name)
        out.append((name, p))
    if len(out) > MAX_FILES:
        raise ReceiptError("too many artifact files")
    return out


def emit_artifact(root, files=None, stream=None, *, repeat=1, max_bytes=MAX_BYTES,
                  max_lines=MAX_LINES, chunk_bytes=CHUNK_BYTES):
    """Stream deterministic tar+gzip bytes as indexed, independently hashed logs.

    Encoding uses a temporary spool, not a second in-memory copy of the files.
    All repetitions together must fit the log tail. Returns the manifest.
    """
    stream = sys.stdout if stream is None else stream
    if type(repeat) is not int or repeat < 1 or type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 48 * 1024:
        raise ReceiptError("invalid repeat or chunk size")
    if type(max_lines) is not int or not 3 <= max_lines <= MAX_LINES:
        raise ReceiptError("invalid log line limit")
    paths = _sources(root, files)
    records, total = [], 0
    with tempfile.TemporaryFile() as payload:
        with gzip.GzipFile(filename="", mode="wb", fileobj=payload, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                for name, path in paths:
                    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                    with os.fdopen(os.open(path, flags), "rb") as src:
                        size = os.fstat(src.fileno()).st_size
                        total += size
                        if total > max_bytes:
                            raise ReceiptError("artifact files exceed uncompressed byte limit")
                        info = tarfile.TarInfo(name)
                        info.size, info.mode, info.mtime = size, 0o644, 0
                        hashed = _HashReader(src)
                        tar.addfile(info, hashed)
                        if hashed.size != size or src.read(1):
                            raise ReceiptError("artifact file changed size during encoding")
                        records.append({"path": name, "size": size, "sha256": hashed.hash.hexdigest()})
        compressed = payload.tell()
        if compressed > MAX_EMIT_COMPRESSED_BYTES:
            raise ReceiptError("compressed artifact exceeds byte limit")
        chunks = math.ceil(compressed / chunk_bytes)
        payload.seek(0)
        digest = hashlib.file_digest(payload, "sha256").hexdigest()
        manifest = {"protocol": PROTOCOL, "id": digest, "encoding": "tar+gzip+base64",
                    "chunks": chunks, "compressed_bytes": compressed,
                    "uncompressed_bytes": total, "files": records}
        line = BEGIN + json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        if len(line.encode()) > MAX_MANIFEST_BYTES:
            raise ReceiptError("artifact manifest is too large")
        # Jobs splits long writes into physical lines. Include wrapped headers,
        # legacy larger payload chunks, and all repetitions in tail accounting.
        physical_lines = math.ceil(len(line.encode()) / PROVIDER_LINE_BYTES) + 1
        for i in range(chunks):
            size = min(chunk_bytes, compressed - i * chunk_bytes)
            record_bytes = len(f"{CHUNK}{digest} {i}/{chunks} ") + 4 * math.ceil(size / 3)
            physical_lines += math.ceil(record_bytes / PROVIDER_LINE_BYTES)
        if repeat * physical_lines > max_lines:
            raise ReceiptError("receipt will not fit retained logs; split the artifact before submitting")
        for _ in range(repeat):
            print(line, file=stream, flush=True)
            payload.seek(0)
            for i in range(chunks):
                data = base64.b64encode(payload.read(chunk_bytes)).decode("ascii")
                print(f"{CHUNK}{digest} {i}/{chunks} {data}", file=stream, flush=True)
            print(END + digest, file=stream, flush=True)
        return manifest


def _validate_manifest(m, max_bytes):
    if not isinstance(m, dict) or m.get("protocol") != PROTOCOL or m.get("encoding") != "tar+gzip+base64":
        raise ReceiptError("unsupported artifact manifest")
    if not isinstance(m.get("id"), str) or not SHA.fullmatch(m["id"]):
        raise ReceiptError("invalid artifact digest")
    for key in ("chunks", "compressed_bytes", "uncompressed_bytes"):
        if type(m.get(key)) is not int or m[key] < 0:
            raise ReceiptError("invalid artifact size")
    if not 1 <= m["chunks"] <= MAX_LINES - 2 or not 1 <= m["compressed_bytes"] <= MAX_COMPRESSED_BYTES:
        raise ReceiptError("artifact exceeds log/size limit")
    if m["uncompressed_bytes"] > max_bytes:
        raise ReceiptError("artifact exceeds uncompressed byte limit")
    files = m.get("files")
    if not isinstance(files, list) or len(files) > MAX_FILES:
        raise ReceiptError("invalid artifact file list")
    names, total = set(), 0
    for f in files:
        if not isinstance(f, dict):
            raise ReceiptError("invalid file record")
        name = _name(f.get("path"))
        if name in names:
            raise ReceiptError("duplicate manifest path")
        names.add(name)
        if type(f.get("size")) is not int or f["size"] < 0:
            raise ReceiptError("invalid file size")
        if not isinstance(f.get("sha256"), str) or not SHA.fullmatch(f["sha256"]):
            raise ReceiptError("invalid file digest")
        total += f["size"]
    if total != m["uncompressed_bytes"]:
        raise ReceiptError("manifest size does not match its files")


def _lines(log, max_log_bytes):
    """Accept plain stdout or a saved Jobs MCP result (without printing its payload)."""
    if hasattr(log, "read"):
        data = log.read(max_log_bytes + 1)
    else:
        with open(log, "rb") as f:
            data = f.read(max_log_bytes + 1)
    if isinstance(data, bytes):
        if len(data) > max_log_bytes:
            raise ReceiptError("log input exceeds byte limit")
        data = data.decode("utf-8")
    elif len(data.encode("utf-8")) > max_log_bytes:
        raise ReceiptError("log input exceeds byte limit")
    try:
        value = json.loads(data)
    except (json.JSONDecodeError, ValueError):
        return data.splitlines()
    if isinstance(value, dict):
        structured = value.get("structuredContent", value)
        outcome = structured.get("outcome", structured)
        if isinstance(outcome, dict) and isinstance(outcome.get("lines"), list):
            return "\n".join(outcome["lines"]).splitlines()
        if isinstance(value.get("content"), list):
            return "\n".join(x.get("text", "") for x in value["content"] if x.get("type") == "text").splitlines()
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return "\n".join(value).splitlines()
    raise ReceiptError("log JSON does not contain Jobs output lines")


def _logical_lines(lines):
    """Join provider fragments of a bounded protocol record, without whitespace.

    Jobs has been observed splitting stdout at exactly 16,384 bytes. Only a
    protocol marker opens a logical record and only a full-sized fragment can
    request continuation. This also handles large manifest / final job JSON.
    New markers end the preceding record (including exact-multiple lengths);
    missing or corrupted fragments then fail normal JSON/base64/hash checks.
    Unfragmented local stdout remains supported. No partial bytes are guessed.
    """
    prefixes = (BEGIN, CHUNK, END, "PRLM_JOB_END ")
    pending, size, limit = [], 0, 0
    for line in lines:
        marker = next((p for p in prefixes if line.startswith(p)), None)
        if pending and marker:
            yield "".join(pending)
            pending, size = [], 0
        if marker:
            limit = (MAX_MANIFEST_BYTES if marker in (BEGIN, "PRLM_JOB_END ")
                     else 4 * (48 * 1024 // 3) + 256 if marker == CHUNK else len(END) + 64)
        elif not pending:
            yield line
            continue
        size += len(line.encode("utf-8"))
        if size > limit:
            raise ReceiptError("logical protocol record exceeds byte limit")
        pending.append(line)
        if len(line.encode("utf-8")) != PROVIDER_LINE_BYTES:
            yield "".join(pending)
            pending, size = [], 0
    if pending:
        yield "".join(pending)


def decode_artifact(log, destination, *, max_bytes=MAX_BYTES, max_log_bytes=MAX_LOG_BYTES):
    """Verify and extract the last complete receipt into a NEW directory.

    A partial trailing repetition is ignored only if a complete valid receipt
    preceded it. Corruption, duplicate chunks, and path hazards fail closed.
    Files are verified in a staging directory and installed atomically.
    """
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ReceiptError("destination already exists; decode into a new directory")
    current, complete = None, None
    with contextlib.ExitStack() as stack:
        for line in _logical_lines(_lines(log, max_log_bytes)):
            if line.startswith(BEGIN):
                if len(line.encode()) > MAX_MANIFEST_BYTES:
                    raise ReceiptError("manifest exceeds byte limit")
                try:
                    manifest = json.loads(line[len(BEGIN):])
                except json.JSONDecodeError as e:
                    raise ReceiptError("invalid manifest JSON") from e
                _validate_manifest(manifest, max_bytes)
                if current is not None:
                    current[1].close()
                f = stack.enter_context(tempfile.TemporaryFile())
                current = [manifest, f, hashlib.sha256(), 0, 0]
            elif line.startswith(CHUNK):
                if current is None:
                    raise ReceiptError("chunk has no opening manifest")
                try:
                    digest, index, encoded = line[len(CHUNK):].split(" ", 2)
                    i, n = map(int, index.split("/"))
                    data = base64.b64decode(encoded, validate=True)
                except (ValueError, TypeError) as e:
                    raise ReceiptError("invalid artifact chunk") from e
                m, f, h, expected, size = current
                if digest != m["id"] or n != m["chunks"] or i != expected or i >= n:
                    raise ReceiptError("duplicate, reordered, or mismatched artifact chunk")
                size += len(data)
                if size > m["compressed_bytes"] or size > MAX_COMPRESSED_BYTES:
                    raise ReceiptError("compressed artifact exceeds declared size")
                f.write(data)
                h.update(data)
                current[3:5] = [expected + 1, size]
            elif line.startswith(END):
                if current is None:
                    raise ReceiptError("closing record has no opening manifest")
                m, f, h, count, size = current
                if line[len(END):] != m["id"] or count != m["chunks"] or size != m["compressed_bytes"]:
                    raise ReceiptError("incomplete artifact")
                if h.hexdigest() != m["id"]:
                    raise ReceiptError("compressed artifact digest mismatch")
                if complete is not None:
                    complete[1].close()
                complete, current = (m, f), None
        if complete is None:
            raise ReceiptError("no complete artifact found")
        manifest, payload = complete
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".hf-receipt-", dir=destination.parent))
        try:
            payload.seek(0)
            expected = {f["path"]: f for f in manifest["files"]}
            seen = set()
            # Include bounded tar headers and padding in the expansion limit.
            archive_limit = max_bytes + len(expected) * 16 * 1024 + 1024 * 1024
            with gzip.GzipFile(fileobj=payload, mode="rb") as gz:
                bounded = _BoundedReader(gz, archive_limit)
                with tarfile.open(fileobj=bounded, mode="r|") as tar:
                    for member in tar:
                        name = _name(member.name)
                        if name in seen or name not in expected:
                            raise ReceiptError("duplicate or unlisted archive path")
                        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.sparse is not None:
                            raise ReceiptError("archive contains a link or non-regular file")
                        if member.size != expected[name]["size"]:
                            raise ReceiptError("archive member size mismatch")
                        seen.add(name)
                        target = staging.joinpath(*PurePosixPath(name).parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        reader = tar.extractfile(member)
                        h, count = hashlib.sha256(), 0
                        with target.open("xb") as output:
                            while True:
                                part = reader.read(1024 * 1024)
                                if not part:
                                    break
                                count += len(part)
                                if count > member.size:
                                    raise ReceiptError("archive member exceeds declared size")
                                output.write(part)
                                h.update(part)
                        if count != member.size or h.hexdigest() != expected[name]["sha256"]:
                            raise ReceiptError("artifact file digest mismatch")
                # Consume the gzip trailer to check its CRC and expansion bound.
                while bounded.read(1024 * 1024):
                    pass
            if seen != set(expected):
                raise ReceiptError("archive omits manifest files")
            if destination.exists() or destination.is_symlink():
                raise ReceiptError("destination appeared during decoding")
            os.rename(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return manifest


def _decimal(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise ValueError("money and rates must be decimal strings, Decimal, or integers")
    try:
        n = Decimal(value)
    except InvalidOperation as e:
        raise ValueError("invalid decimal") from e
    if not n.is_finite() or n < 0:
        raise ValueError("money and rates must be finite and nonnegative")
    return n


def timeout_seconds(value):
    if type(value) is int:
        if value <= 0:
            raise ValueError("timeout must be positive")
        return value
    if not isinstance(value, str):
        raise ValueError("timeout must be seconds or a duration string")
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([smh]?)", value.strip())
    if not match:
        raise ValueError("invalid timeout")
    seconds = Decimal(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600}[match[2]]
    if seconds <= 0:
        raise ValueError("timeout must be positive")
    return int(seconds.to_integral_value(rounding=ROUND_CEILING))


def cost_ceiling(hourly_rate, timeout):
    """Minute billing rounded upward to cents, including fractional minutes."""
    rate = _decimal(hourly_rate)
    if rate <= 0:
        raise ValueError("hourly rate must be positive")
    seconds = timeout_seconds(timeout)
    minutes = (seconds + 59) // 60
    return (rate * Decimal(minutes) / Decimal(60)).quantize(Decimal("0.01"), rounding=ROUND_CEILING)


class BudgetLedger:
    """Atomic, lock-protected reservations for one authorized campaign."""
    def __init__(self, path, cap="30.00"):
        self.path, self.cap = Path(path), _decimal(cap)
        if not 0 < self.cap <= MAX_CAP_USD:
            raise ValueError("campaign cap must be positive and no greater than USD 30")

    @staticmethod
    def _committed(data):
        return sum((_decimal(r["actual_usd"] if r["actual_usd"] is not None else r["ceiling_usd"])
                    for r in data["reservations"].values()), Decimal(0))

    @contextlib.contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(self.path) + ".lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                data = json.loads(self.path.read_text())
                if data.get("schema") != "prlm.hf.budget.v1" or _decimal(data["cap_usd"]) != self.cap:
                    raise ValueError("ledger schema/cap mismatch")
            else:
                data = {"schema": "prlm.hf.budget.v1", "cap_usd": str(self.cap), "reservations": {}}
            if self._committed(data) > self.cap:
                raise ValueError("existing ledger is over budget")
            yield data

    def _save(self, data):
        fd, name = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, sort_keys=True, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def reserve(self, reservation_id, hourly_rate, timeout, *, job_id=None):
        if not isinstance(reservation_id, str) or not reservation_id:
            raise ValueError("reservation ID is required")
        rate, seconds = _decimal(hourly_rate), timeout_seconds(timeout)
        ceiling = cost_ceiling(rate, seconds)
        record = {"hourly_rate_usd": str(rate), "timeout_seconds": seconds,
                  "ceiling_usd": str(ceiling), "actual_usd": None, "job_id": job_id}
        with self._locked() as data:
            previous = data["reservations"].get(reservation_id)
            if previous:
                if (_decimal(previous["hourly_rate_usd"]) != rate or previous["timeout_seconds"] != seconds
                        or (job_id is not None and previous["job_id"] != job_id)):
                    raise ValueError("reservation ID reused with different terms")
                return dict(previous)
            if job_id is not None and any(r["job_id"] == job_id for r in data["reservations"].values()):
                raise ValueError("job ID already has a reservation")
            if self._committed(data) + ceiling > self.cap:
                raise ValueError("reservation exceeds the USD campaign cap")
            data["reservations"][reservation_id] = record
            self._save(data)
            return dict(record)

    def bind(self, reservation_id, job_id):
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job ID is required")
        with self._locked() as data:
            record = data["reservations"][reservation_id]
            if record["job_id"] not in (None, job_id):
                raise ValueError("reservation already bound to a different job")
            if any(k != reservation_id and r["job_id"] == job_id for k, r in data["reservations"].items()):
                raise ValueError("job ID already has a reservation")
            record["job_id"] = job_id
            self._save(data)
            return dict(record)

    def settle(self, reservation_id, actual_usd):
        actual = _decimal(actual_usd)
        with self._locked() as data:
            record = data["reservations"][reservation_id]
            if actual > _decimal(record["ceiling_usd"]):
                raise ValueError("reported actual exceeds reservation ceiling; reconcile provider billing")
            if record["actual_usd"] is not None and _decimal(record["actual_usd"]) != actual:
                raise ValueError("settled actual cannot be silently rewritten")
            record["actual_usd"] = str(actual)
            self._save(data)
            return dict(record)

    def tighten_terminal_bound(self, reservation_id, provider, *, hardware_only=False):
        """Retain an upper bound from a terminal lifetime, never an actual charge.

        Starting/Running time is at most creation-to-finish elapsed time. Round
        that entire interval up and add two extra minutes to cover separate
        state rounding. This deliberately includes nonbillable scheduling time.
        The caller must verify the provider rate and that no ports or other
        separately metered resources were requested. Provider bytes are retained
        by the caller; their digest is bound here. A live job cannot release funds.
        """
        if hardware_only is not True or not isinstance(provider, dict):
            raise ValueError("explicit hardware-only billing scope required")
        stage = provider.get("status", {}).get("stage")
        if stage not in ("COMPLETED", "ERROR", "CANCELED", "CANCELLED"):
            raise ValueError("terminal provider status required")
        times = []
        for key in ("created_at", "finished_at"):
            value = provider.get(key)
            if not isinstance(value, str):
                raise ValueError("complete provider timestamps required")
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if timestamp.utcoffset() is None:
                raise ValueError("timezone-aware provider timestamps required")
            times.append(timestamp)
        elapsed = (times[1] - times[0]).total_seconds()
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid provider lifetime")
        seconds = math.ceil(elapsed) + 120
        evidence = {"method": "terminal-total-lifetime-plus-two-minute-rounding-allowance",
                    "provider_sha256": hashlib.sha256(json.dumps(provider, sort_keys=True,
                        separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                    "created_at": provider["created_at"], "finished_at": provider["finished_at"],
                    "terminal_stage": stage, "elapsed_seconds": elapsed,
                    "billing_upper_seconds": seconds, "hardware_only": True,
                    "pricing_source": "https://huggingface.co/docs/hub/jobs-pricing",
                    "is_actual_billed_charge": False}
        with self._locked() as data:
            record = data["reservations"][reservation_id]
            if not provider.get("id") or provider["id"] != record["job_id"]:
                raise ValueError("terminal receipt belongs to a different reservation")
            if record["actual_usd"] is not None:
                raise ValueError("measured charges must not be replaced with a bound")
            bound = cost_ceiling(record["hourly_rate_usd"], seconds)
            old = _decimal(record["ceiling_usd"])
            if bound < old:
                record.setdefault("initial_ceiling_usd", str(old))
                record["ceiling_usd"] = str(bound)
                record["terminal_upper_bound_evidence"] = evidence
                self._save(data)
            return dict(record)

    def status(self):
        with self._locked() as data:
            result = dict(data)
            committed = self._committed(data)
            result.update(committed_usd=str(committed), remaining_usd=str(self.cap - committed))
            return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("root")
    enc.add_argument("files", nargs="*")
    enc.add_argument("--repeat", type=int, default=1)
    enc.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    dec = sub.add_parser("decode")
    dec.add_argument("log")
    dec.add_argument("destination")
    dec.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    budget = sub.add_parser("budget")
    budget.add_argument("ledger")
    ops = budget.add_subparsers(dest="budget_operation", required=True)
    reserve = ops.add_parser("reserve")
    reserve.add_argument("reservation_id")
    reserve.add_argument("--rate", required=True)
    reserve.add_argument("--timeout", required=True)
    bind = ops.add_parser("bind")
    bind.add_argument("reservation_id")
    bind.add_argument("job_id")
    settle = ops.add_parser("settle")
    settle.add_argument("reservation_id")
    settle.add_argument("--actual", required=True)
    ops.add_parser("status")
    a = parser.parse_args(argv)
    if a.operation == "encode":
        emit_artifact(a.root, a.files or None, repeat=a.repeat, max_bytes=a.max_bytes)
        return
    if a.operation == "decode":
        result = decode_artifact(a.log, a.destination, max_bytes=a.max_bytes)
    else:
        ledger = BudgetLedger(a.ledger)
        if a.budget_operation == "reserve":
            ledger.reserve(a.reservation_id, a.rate, a.timeout)
        elif a.budget_operation == "bind":
            ledger.bind(a.reservation_id, a.job_id)
        elif a.budget_operation == "settle":
            ledger.settle(a.reservation_id, a.actual)
        result = ledger.status()
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
