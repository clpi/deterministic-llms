"""Experimental exact storage codec; not installed in the live Journal.

Legacy SQLite TEXT remains literal, including text resembling a codec record.
Encoded SQLite BLOB values carry a fixed header and either an inline zlib stream
or a flat, bounded list of SHA-256 addressed byte fragments. Fragments are raw
data after one decompression; they are never interpreted as further references.
Every read revalidates fragment and complete-body identities. Public digests
provide integrity, not authentication of a writer who can replace all evidence.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import zlib


MAGIC = b"\x00PRLM-PAYLOAD-1\n"
HEADER = struct.Struct(">cQ32s")
MAX_BODY = 64 << 20
MIN_CHUNK = 2 << 10
MAX_CHUNK = 32 << 10
CHUNK_MASK = (1 << 13) - 1
MAX_PARTS = 32768
MAX_RECIPE = 4 << 20
MIN_BODY = 256
TABLE = "_prlm_payload_chunks_v1"
_GEAR = tuple(int.from_bytes(hashlib.sha256(b"prlm-byte-chunker-v1/" + bytes([i])).digest()[:8], "big")
              for i in range(256))
_MASK64 = (1 << 64) - 1


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _size(value, maximum, minimum=0):
    return type(value) is int and minimum <= value <= maximum


def _text(text):
    require(type(text) is str, "literal body must be TEXT")
    # An initial character bound prevents allocating arbitrary oversized UTF-8.
    require(len(text) <= MAX_BODY, "body exceeds byte bound")
    raw = text.encode("utf-8")
    require(len(raw) <= MAX_BODY, "body exceeds byte bound")
    return raw


def chunks(raw):
    """Deterministic gear boundaries; no text/JSON interpretation or editing."""
    require(type(raw) is bytes and len(raw) <= MAX_BODY, "bounded raw body required")
    start, rolling = 0, 0
    for offset, byte in enumerate(raw, 1):
        rolling = ((rolling << 1) + _GEAR[byte]) & _MASK64
        length = offset - start
        if length >= MIN_CHUNK and (rolling & CHUNK_MASK == 0 or length >= MAX_CHUNK):
            yield raw[start:offset]
            start, rolling = offset, 0
    if start < len(raw):
        yield raw[start:]


def _inflate(data, expected, maximum):
    require(type(data) is bytes and _size(expected, maximum) and len(data) <= maximum,
            "compressed payload exceeds its bounded envelope")
    try:
        stream = zlib.decompressobj()
        raw = stream.decompress(data, expected + 1)
    except zlib.error as error:
        raise ValueError("invalid compressed payload") from error
    require(len(raw) == expected and stream.eof and not stream.unused_data and not stream.unconsumed_tail,
            "compressed payload is truncated, concatenated, trailing, or expands beyond its bound")
    return raw


class SQLiteStore:
    """Flat content store in the caller's transaction; no implicit commit/cache."""
    def __init__(self, db, *, create=False):
        require(isinstance(db, sqlite3.Connection), "SQLite connection required")
        self.db = db
        if create:
            db.execute("CREATE TABLE IF NOT EXISTS " + TABLE +
                       " (digest TEXT PRIMARY KEY, encoding TEXT NOT NULL, raw_bytes INTEGER NOT NULL, data BLOB NOT NULL)")

    def get(self, digest):
        require(_digest(digest), "invalid fragment digest")
        try:
            row = self.db.execute("SELECT encoding,raw_bytes,CASE WHEN typeof(data)='blob' AND length(data)<=? "
                                  "THEN data ELSE NULL END FROM " + TABLE + " WHERE digest=?",
                                  (MAX_CHUNK, digest)).fetchone()
        except sqlite3.Error as error:
            raise ValueError("content store is missing or incompatible") from error
        require(row is not None, "missing content-addressed fragment")
        encoding, size, data = row
        require(_size(size, MAX_CHUNK, 1) and type(data) is bytes and len(data) <= MAX_CHUNK,
                "invalid fragment storage envelope")
        if encoding == "raw":
            require(len(data) == size, "raw fragment size differs")
            raw = data
        elif encoding == "zlib":
            raw = _inflate(data, size, MAX_CHUNK)
        else:
            raise ValueError("unknown fragment encoding")
        require(sha(raw) == digest, "fragment content digest differs")
        return raw

    def put(self, raw):
        require(type(raw) is bytes and _size(len(raw), MAX_CHUNK, 1), "bounded nonempty fragment required")
        digest = sha(raw)
        existing = self.db.execute("SELECT 1 FROM " + TABLE + " WHERE digest=?", (digest,)).fetchone()
        if existing is not None:
            require(self.get(digest) == raw, "existing fragment identity conflicts")
            return digest
        compressed = zlib.compress(raw, level=6)
        encoding, data = ("zlib", compressed) if len(compressed) < len(raw) else ("raw", raw)
        self.db.execute("INSERT INTO " + TABLE + " VALUES (?,?,?,?)", (digest, encoding, len(raw), data))
        return digest


def _frame(mode, raw, data):
    return MAGIC + HEADER.pack(mode, len(raw), hashlib.sha256(raw).digest()) + data


def encode_compressed(text):
    """Fair conventional comparator: independently compress each complete body."""
    raw = _text(text)
    packed = _frame(b"Z", raw, zlib.compress(raw, level=6))
    return packed if len(packed) < len(raw) else text


def encode(text, store):
    raw = _text(text)
    if len(raw) < MIN_BODY:
        return text
    parts = []
    for fragment in chunks(raw):
        require(len(parts) < MAX_PARTS, "body needs too many fragments")
        parts.append([store.put(fragment), len(fragment)])
    recipe = json.dumps({"parts": parts}, separators=(",", ":"), ensure_ascii=True).encode()
    require(len(recipe) <= MAX_RECIPE, "fragment recipe exceeds bound")
    return _frame(b"C", raw, recipe)


def _recipe(data, expected):
    require(len(data) <= MAX_RECIPE, "fragment recipe exceeds bound")
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "duplicate recipe field")
            value[key] = item
        return value
    try:
        value = json.loads(data, object_pairs_hook=pairs,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite recipe value")))
    except (RecursionError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid fragment recipe") from error
    require(type(value) is dict and set(value) == {"parts"} and type(value["parts"]) is list
            and len(value["parts"]) <= MAX_PARTS, "invalid flat fragment inventory")
    total = 0
    for part in value["parts"]:
        require(type(part) is list and len(part) == 2 and _digest(part[0]) and _size(part[1], MAX_CHUNK, 1),
                "invalid flat fragment reference")
        total += part[1]
        require(total <= expected, "fragment inventory expands beyond declared body")
    require(total == expected, "fragment inventory omits declared body bytes")
    return value["parts"]


def decode(body, store=None):
    """Return exact original TEXT; never accept a partial result on corruption."""
    if type(body) is str:
        _text(body)
        return body
    require(type(body) is bytes and len(body) >= len(MAGIC) + HEADER.size and body.startswith(MAGIC),
            "unknown stored body representation")
    mode, size, digest = HEADER.unpack(body[len(MAGIC):len(MAGIC) + HEADER.size])
    require(_size(size, MAX_BODY), "declared body exceeds byte bound")
    require(mode in (b"Z", b"C") and len(body) - len(MAGIC) - HEADER.size <= (MAX_BODY if mode == b"Z" else MAX_RECIPE),
            "unknown body codec or oversized encoded payload")
    data = body[len(MAGIC) + HEADER.size:]
    if mode == b"Z":
        raw = _inflate(data, size, MAX_BODY)
    elif mode == b"C":
        parts = _recipe(data, size)
        require(store is not None, "fragment store required")
        fragments = []
        for key, length in parts:
            fragment = store.get(key)
            require(type(fragment) is bytes and len(fragment) == length and sha(fragment) == key,
                    "returned fragment differs from its body reference")
            fragments.append(fragment)
        raw = b"".join(fragments)
    else:
        raise ValueError("unknown body codec version")
    require(len(raw) == size and hashlib.sha256(raw).digest() == digest, "complete body digest differs")
    try:
        return raw.decode("utf-8")
    except UnicodeError as error:
        raise ValueError("decoded Journal body is not UTF-8 TEXT") from error
