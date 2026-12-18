"""Offline payload-codec experiment on copies; never edits a source Journal.

This is not a new benchmark protocol or a live Journal migration. Compact
copies require this experimental decoder. The unchanged Journal is exercised
only after exact materialization into another ordinary legacy SQLite copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import journal_payloads as P


TABLES = ("events", "heads", "publications", "states")
BODY_TABLES = frozenset({"events", "publications", "states"})
SCHEMA = "prlm.journal-payload-experiment.v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def file_identity(path):
    result = hashlib.sha256(); size = 0
    with Path(path).open("rb") as source:
        while data := source.read(65536):
            result.update(data); size += len(data)
    return {"bytes": size, "sha256": result.hexdigest()}


def _open(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    # Hold one snapshot across schema, events, heads and states. A read-only
    # connection alone permits successive SELECTs to see different WAL commits.
    db.execute("BEGIN")
    return db


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _schema(db):
    rows = list(db.execute("SELECT type,name,tbl_name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
    rows = [row for row in rows if row[1] != P.TABLE]
    P.require({row[1] for row in rows if row[0] == "table"} == set(TABLES)
              and all(row[0] in ("table", "index") and row[2] in TABLES for row in rows),
              "experiment requires the ordinary four-table Journal schema")
    return rows


def _columns(db, table):
    return [row[1] for row in db.execute("PRAGMA table_info(" + _quote(table) + ")")]


def _value(value):
    if value is None:
        return ["null"]
    if type(value) is str:
        return ["text", value]
    if type(value) is int:
        return ["integer", value]
    if type(value) is bytes:
        return ["blob", value.hex()]
    if type(value) is float:
        return ["real", value]
    raise ValueError("unsupported SQLite value")


def semantic_identity(path):
    """Hash schema and every decoded record, including explicit SQLite rowids."""
    started = time.perf_counter()
    db = _open(path); store = P.SQLiteStore(db)
    digest, counts, decoded_bytes, decode_seconds = hashlib.sha256(), {}, 0, 0.0
    try:
        schema = _schema(db)
        properties = {name: db.execute("PRAGMA " + name).fetchone()[0]
                      for name in ("page_size", "user_version", "application_id", "encoding")}
        digest.update((canonical({"schema": schema, "properties": properties}) + "\n").encode())
        for table in TABLES:
            columns = _columns(db, table)
            body_index = columns.index("body") + 1 if table in BODY_TABLES else None
            counts[table] = 0
            for record in db.execute("SELECT rowid,* FROM " + _quote(table) + " ORDER BY rowid"):
                values = list(record)
                if body_index is not None:
                    before = time.perf_counter()
                    values[body_index] = P.decode(values[body_index], store)
                    decode_seconds += time.perf_counter() - before
                    decoded_bytes += len(values[body_index].encode())
                digest.update((canonical([table, columns, [_value(value) for value in values]]) + "\n").encode())
                counts[table] += 1
    finally:
        db.close()
    return {"sha256": digest.hexdigest(), "records": counts, "decoded_body_bytes": decoded_bytes,
            "scan_decode_and_identity_seconds": time.perf_counter() - started, "decode_only_seconds": decode_seconds}


def materialize(source, destination, *, mode="legacy"):
    """Build a fresh copy, preserving schema, rowids, and all non-body columns."""
    P.require(mode in ("legacy", "inline-zlib", "cas"), "unknown experiment copy mode")
    source, destination = Path(source), Path(destination)
    P.require(source.is_file() and not source.is_symlink() and not destination.exists(), "regular source and fresh copy path required")
    destination.parent.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter(); original = file_identity(source)
    reader = _open(source); writer = sqlite3.connect(destination)
    encoded, literal, encode_seconds, decode_seconds = 0, 0, 0.0, 0.0
    try:
        schema = _schema(reader)
        for pragma in ("page_size", "user_version", "application_id"):
            value = reader.execute("PRAGMA " + pragma).fetchone()[0]
            P.require(type(value) is int, "integer SQLite property required")
            writer.execute("PRAGMA " + pragma + "=" + str(value))
        P.require(reader.execute("PRAGMA encoding").fetchone()[0] == "UTF-8", "UTF-8 Journal required")
        with writer:
            for kind, name, table, sql in schema:
                if kind == "table":
                    writer.execute(sql)
            target_store = P.SQLiteStore(writer, create=mode == "cas")
            source_store = P.SQLiteStore(reader)
            for table in TABLES:
                columns = _columns(reader, table)
                body_index = columns.index("body") + 1 if table in BODY_TABLES else None
                statement = ("INSERT INTO " + _quote(table) + " (rowid," + ",".join(map(_quote, columns)) + ") VALUES ("
                             + ",".join("?" for _ in range(len(columns) + 1)) + ")")
                for record in reader.execute("SELECT rowid,* FROM " + _quote(table) + " ORDER BY rowid"):
                    values = list(record)
                    if body_index is not None:
                        before = time.perf_counter()
                        text = P.decode(values[body_index], source_store)
                        decode_seconds += time.perf_counter() - before
                        before = time.perf_counter()
                        values[body_index] = (P.encode(text, target_store) if mode == "cas" else
                                              P.encode_compressed(text) if mode == "inline-zlib" else text)
                        encode_seconds += time.perf_counter() - before
                        if type(values[body_index]) is bytes:
                            encoded += 1
                        else:
                            literal += 1
                    writer.execute(statement, values)
            for kind, name, table, sql in schema:
                if kind == "index":
                    writer.execute(sql)
        chunks = {"count": 0, "raw_bytes": 0, "stored_bytes": 0}
        if mode == "cas":
            count, raw, stored = writer.execute("SELECT count(*),coalesce(sum(raw_bytes),0),coalesce(sum(length(data)),0) FROM " + P.TABLE).fetchone()
            chunks = {"count": count, "raw_bytes": raw, "stored_bytes": stored}
        P.require(writer.execute("PRAGMA integrity_check").fetchone() == ("ok",), "copy failed SQLite integrity check")
    except BaseException:
        writer.close(); reader.close()
        destination.unlink(missing_ok=True)
        raise
    else:
        writer.close(); reader.close()
    if file_identity(source) != original:
        destination.unlink(missing_ok=True)
        raise ValueError("source main SQLite file changed during copy")
    return {"mode": mode, "original": original, "copy": file_identity(destination),
            "copy_seconds": time.perf_counter() - began, "body_encode_seconds": encode_seconds,
            "source_body_decode_seconds": decode_seconds, "encoded_bodies": encoded, "literal_bodies": literal,
            "unique_fragments": chunks}


def legacy_checks(path):
    import executable_relations_benchmark as B
    import executable_work as W
    from incremental_journal import Journal
    started = time.perf_counter()
    journal = Journal(path, B.registry())
    audit = journal.audit_storage()
    P.require(journal.replay("live").export() == journal.checkout("live").export(), "unchanged Journal replay differs")
    case = Path(path).name.split("-retained_repair")[0]
    work = W.Work(journal, "live", retain_counterexamples=True)
    value = work.current(case).value
    return {"storage_audit": audit, "branch_replay_equal": True, "current_answer_sha256": B.digest(value),
            "status": value["status"], "seconds": time.perf_counter() - started}


def measure(source_directory, output, *, check_journals=True):
    source_directory, output = Path(source_directory), Path(output)
    P.require(source_directory.is_dir() and not output.exists(), "existing source directory and fresh experiment directory required")
    output.mkdir(parents=True)
    paths = sorted(source_directory.glob("*.sqlite"))
    P.require(paths, "nonempty original Journal inventory required")
    rows = []
    for source in paths:
        print("measuring " + source.name, flush=True)
        original = semantic_identity(source)
        row = {"journal": source.name, "source": file_identity(source), "original_scan": original, "modes": {}}
        for mode in ("legacy", "inline-zlib", "cas"):
            target = output / mode / source.name
            record = materialize(source, target, mode=mode)
            # Two sequential complete readbacks expose the cost of the decode
            # route. They are warm/fixture measurements, not production p99s.
            scans = [semantic_identity(target), semantic_identity(target)]
            P.require(all(scan["sha256"] == original["sha256"] for scan in scans), "decoded row/schema identity changed")
            record["readback_scans"] = scans
            row["modes"][mode] = record
        legacy = output / "materialized" / source.name
        row["materialization"] = materialize(output / "cas" / source.name, legacy, mode="legacy")
        restored = semantic_identity(legacy)
        P.require(restored["sha256"] == original["sha256"], "materialization changed record or publication cursor identity")
        row["materialized_identity"] = restored
        if check_journals:
            row["unchanged_journal_checks"] = legacy_checks(legacy)
        P.require(file_identity(source) == row["source"], "original evidence was mutated")
        rows.append(row)
        (output / "CHECKPOINT.json").write_text(json.dumps({"schema": SCHEMA, "journals": rows}, sort_keys=True, indent=2) + "\n")
    totals = {"original_bytes": sum(row["source"]["bytes"] for row in rows)}
    for mode in ("legacy", "inline-zlib", "cas"):
        totals[mode] = {"bytes": sum(row["modes"][mode]["copy"]["bytes"] for row in rows),
                        "copy_seconds": sum(row["modes"][mode]["copy_seconds"] for row in rows),
                        "body_encode_seconds": sum(row["modes"][mode]["body_encode_seconds"] for row in rows),
                        "first_full_scan_seconds": sum(row["modes"][mode]["readback_scans"][0]["scan_decode_and_identity_seconds"] for row in rows),
                        "second_full_scan_seconds": sum(row["modes"][mode]["readback_scans"][1]["scan_decode_and_identity_seconds"] for row in rows),
                        "second_decode_only_seconds": sum(row["modes"][mode]["readback_scans"][1]["decode_only_seconds"] for row in rows)}
    result = {"schema": SCHEMA, "experimental_only": True, "source_directory": str(source_directory.resolve()),
              "codec_sha256": file_identity(Path(P.__file__))["sha256"], "measure_source_sha256": file_identity(Path(__file__))["sha256"],
              "source_main_files_unchanged": True, "decoded_records_and_schema_exact": True,
              "source_identity_scope": "Main SQLite files only; WAL sidecars are not covered by file SHA. All copy and identity reads hold one explicit read transaction.",
              "unchanged_journal_checks_run": check_journals, "new_model_calls": 0, "totals": totals, "journals": rows,
              "limits": {"body_bytes": P.MAX_BODY, "chunk_bytes": P.MAX_CHUNK, "parts": P.MAX_PARTS, "recipe_bytes": P.MAX_RECIPE},
              "scope": "Offline compaction of copies, exact record/schema/rowid identities, two sequential full readbacks and optional unchanged-Journal checks after legacy materialization. No end-to-end service latency, concurrency, crash-recovery, universal scaling, or live compatibility claim."}
    (output / "RESULTS.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-journal-checks", action="store_true")
    args = parser.parse_args(argv)
    result = measure(args.journals, args.output, check_journals=not args.skip_journal_checks)
    print(json.dumps(result["totals"], sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
