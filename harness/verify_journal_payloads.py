"""Independently check an offline payload experiment's exact storage equivalence.

This verifier imports neither the experimental codec nor its measurement helper.
It reads quiescent SQLite artifacts, decodes the documented flat frame format,
and compares every original row/rowid/column and schema against all four copies.
It does not execute a model, replay the program runtime, or test live migration.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import struct
import sys
import zlib


MAGIC = b"\x00PRLM-PAYLOAD-1\n"
HEADER = struct.Struct(">cQ32s")
MAX_BODY, MAX_CHUNK, MAX_RECIPE, MAX_PARTS = 64 << 20, 32 << 10, 4 << 20, 32768
TABLES = ("events", "heads", "publications", "states")
MODES = ("legacy", "inline-zlib", "cas", "materialized")
CHUNKS = "_prlm_payload_chunks_v1"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    size, digest = 0, hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(65536):
            size += len(data)
            digest.update(data)
    return {"bytes": size, "sha256": digest.hexdigest()}


def parse(data):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "duplicate JSON field")
            value[key] = item
        return value
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def open_artifact(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "regular SQLite artifact required")
    wal = Path(str(path) + "-wal")
    require(not wal.exists() or wal.stat().st_size == 0,
            "this artifact verifier requires quiescent files without uncheckpointed WAL")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("BEGIN")
    return connection


def inflate(data, size):
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data, size + 1)
    require(len(raw) == size and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
            "invalid, trailing, or excessive compressed data")
    return raw


def decode(connection, body):
    if type(body) is str:
        require(len(body.encode()) <= MAX_BODY, "literal body exceeds bound")
        return body
    prefix = len(MAGIC) + HEADER.size
    require(type(body) is bytes and len(body) >= prefix and body.startswith(MAGIC), "invalid encoded frame")
    mode, size, digest = HEADER.unpack(body[len(MAGIC):prefix])
    require(size <= MAX_BODY and mode in (b"Z", b"C"), "unknown or oversized frame")
    require(len(body) - prefix <= (MAX_BODY if mode == b"Z" else MAX_RECIPE), "encoded frame exceeds bound")
    data = body[prefix:]
    if mode == b"Z":
        raw = inflate(data, size)
    else:
        recipe = parse(data)
        require(type(recipe) is dict and set(recipe) == {"parts"} and type(recipe["parts"]) is list
                and len(recipe["parts"]) <= MAX_PARTS, "invalid flat recipe")
        total, fragments = 0, []
        for part in recipe["parts"]:
            require(type(part) is list and len(part) == 2, "invalid fragment reference")
            key, length = part
            require(type(key) is str and len(key) == 64 and all(c in "0123456789abcdef" for c in key)
                    and type(length) is int and 0 < length <= MAX_CHUNK, "invalid fragment identity")
            total += length
            require(total <= size, "fragment expansion exceeds declared body")
        require(total == size, "fragment inventory differs from declared body")
        for key, length in recipe["parts"]:
            row = connection.execute("SELECT encoding,raw_bytes,CASE WHEN typeof(data)='blob' AND length(data)<=? "
                                     "THEN data ELSE NULL END FROM " + CHUNKS + " WHERE digest=?",
                                     (MAX_CHUNK, key)).fetchone()
            require(row is not None, "missing fragment")
            encoding, expected, stored = row
            require(type(expected) is int and expected == length and type(stored) is bytes
                    and encoding in ("raw", "zlib"), "invalid fragment envelope")
            chunk = stored if encoding == "raw" else inflate(stored, expected)
            require(len(chunk) == expected and sha(chunk) == key, "fragment identity differs")
            fragments.append(chunk)
        raw = b"".join(fragments)
    require(len(raw) == size and hashlib.sha256(raw).digest() == digest, "complete body identity differs")
    return raw.decode("utf-8")


def schema(connection, *, compact=False):
    rows = list(connection.execute("SELECT type,name,tbl_name,sql FROM sqlite_master "
                                   "WHERE sql IS NOT NULL ORDER BY type,name"))
    tables = {row[1] for row in rows if row[0] == "table"}
    require(tables == set(TABLES) | ({CHUNKS} if compact else set()), "unexpected table inventory")
    return [row for row in rows if row[1] != CHUNKS]


def compare(source, target, *, compact=False):
    require(schema(source) == schema(target, compact=compact), "SQL schema/indexes differ")
    for prop in ("page_size", "user_version", "application_id", "encoding"):
        require(source.execute("PRAGMA " + prop).fetchone() == target.execute("PRAGMA " + prop).fetchone(),
                "SQLite property differs: " + prop)
    counts, body_bytes = {}, 0
    for table in TABLES:
        columns = [row[1] for row in source.execute("PRAGMA table_info(" + quote(table) + ")")]
        require(columns == [row[1] for row in target.execute("PRAGMA table_info(" + quote(table) + ")")],
                "column definitions differ")
        body = columns.index("body") + 1 if "body" in columns else None
        if body is not None:
            for db in (source, target):
                maximum = db.execute("SELECT coalesce(max(length(CAST(body AS BLOB))),0) FROM " + quote(table)).fetchone()[0]
                require(maximum <= MAX_BODY + len(MAGIC) + HEADER.size, "stored body exceeds read bound")
        statement = "SELECT rowid,* FROM " + quote(table) + " ORDER BY rowid"
        counts[table] = 0
        for original, copied in itertools.zip_longest(source.execute(statement), target.execute(statement)):
            require(original is not None and copied is not None, "row inventory differs")
            values = list(copied)
            if body is not None:
                require(type(original[body]) is str, "original artifact must contain legacy TEXT bodies")
                values[body] = decode(target, values[body])
                body_bytes += len(original[body].encode())
            require(tuple(values) == original, "rowid, decoded body, or non-body column differs in " + table)
            counts[table] += 1
    return {"records": counts, "row_comparisons": sum(counts.values()), "decoded_body_bytes": body_bytes}


def verify(experiment, *, source=None):
    experiment = Path(experiment)
    result_path = experiment / "RESULTS.json"
    encoded = result_path.read_bytes()
    require(len(encoded) <= 4 << 20, "experiment result exceeds bound")
    report = parse(encoded)
    source = Path(source or report["source_directory"])
    journals = report["journals"]
    require(type(journals) is list and 1 <= len(journals) <= 256, "bounded nonempty journal inventory required")
    names = [row["journal"] for row in journals]
    require(all(type(name) is str and Path(name).name == name and "\\" not in name for name in names)
            and len(set(names)) == len(names)
            and set(names) == {path.name for path in source.glob("*.sqlite")}, "source journal inventory differs")
    totals = {name: 0 for name in ("source", *MODES)}
    verified, comparisons, publications = [], 0, 0
    for row in journals:
        name = row["journal"]
        source_identity = identity(source / name)
        require(source_identity == row["source"], "original main-file identity differs")
        totals["source"] += source_identity["bytes"]
        original = open_artifact(source / name)
        observations = {}
        try:
            for mode in MODES:
                path = experiment / mode / name
                actual = identity(path)
                expected = row["materialization"]["copy"] if mode == "materialized" else row["modes"][mode]["copy"]
                require(actual["bytes"] == expected["bytes"], "copy file size differs")
                if mode != "materialized":
                    require(actual == expected, "retained copy-time file identity differs")
                copied = open_artifact(path)
                try:
                    equality = compare(original, copied, compact=mode == "cas")
                finally:
                    copied.close()
                observations[mode] = {**equality, "current_main_file": actual,
                                      "copy_time_sha256": expected["sha256"],
                                      "copy_time_hash_matches_current_file": actual == expected}
                totals[mode] += actual["bytes"]
                comparisons += equality["row_comparisons"]
        finally:
            original.close()
        counts = observations["legacy"]["records"]
        publications += counts["publications"]
        audit = row.get("unchanged_journal_checks")
        if audit is not None:
            require(audit["branch_replay_equal"] is True and audit["storage_audit"]["verified"] is True
                    and all(audit["storage_audit"][key] == value for key, value in counts.items()),
                    "recorded Journal audit counts differ")
        require(identity(source / name) == source_identity, "source main file changed during independent verification")
        verified.append({"journal": name, "source_main_file": source_identity, "modes": observations,
                         "reported_runtime_status": None if audit is None else audit["status"],
                         "recorded_runtime_audit_counts_match": audit is not None})
    require(totals["source"] == report["totals"]["original_bytes"]
            and all(totals[mode] == report["totals"][mode]["bytes"] for mode in MODES[:-1]),
            "reported physical-byte totals differ")
    return {"schema": "prlm.journal-payload-independent-review.v1", "exact_storage_equivalence": True,
            "verifier_sha256": identity(Path(__file__))["sha256"], "experiment_results_sha256": sha(encoded),
            "journal_count": len(verified), "row_comparisons": comparisons, "original_publication_rows": publications,
            "physical_bytes": totals,
            "ratios": {"raw_to_cas": totals["source"] / totals["cas"],
                       "inline_zlib_to_cas": totals["inline-zlib"] / totals["cas"]},
            "new_model_calls": 0, "runtime_replay_run_by_this_verifier": False,
            "scope": "Independent flat-frame decoding and exact row/schema/rowid comparison of quiescent offline copies. "
                     "Materialized copy-time hashes precede Journal initialization; current post-audit identities are recorded separately. "
                     "Runtime audit results are cross-checked as recorded evidence, not rerun here. No live integration, crash recovery, "
                     "production speedup, model-quality improvement, or authentication beyond the supplied source identities is claimed.",
            "journals": verified}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        result = verify(args.experiment, source=args.source)
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, zlib.error) as error:
        print(json.dumps({"exact_storage_equivalence": False, "error": str(error)}, sort_keys=True))
        return 1
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
        print(json.dumps({key: value for key, value in result.items() if key != "journals"}, sort_keys=True, indent=2))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
