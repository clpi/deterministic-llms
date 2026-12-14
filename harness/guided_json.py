"""Engine-side JSON constraint for the json_constrained cell.

The constraint is a declared JSON envelope: one object, declared root keys, and
declared container types. It runs inside one generation call by masking every
token that would leave the envelope. It is not a semantic program grammar and it
never supplies an answer; admission still checks the whole program.

No model, tokenizer or GPU is imported here. Token pieces are supplied as raw
bytes so this module stays testable offline and independent of the vocabulary.
"""
from __future__ import annotations

import hashlib
import json

ID = "prlm.guided-json.v1"
MAX_STRING = 8192
WS = frozenset(b" \t\r\n")

RELATIONS = {
    "type": "object",
    "properties": {"kind": {"enum": ["relations"]},
                   "nodes": {"type": "object"},
                   "metrics": {"type": "object"}},
    "required": ["kind", "nodes", "metrics"],
    "additionalProperties": False,
}
NUMERIC = {
    "type": "object",
    "properties": {"metrics": {"type": "object"}, "constraints": {"type": "array"}},
    "required": ["metrics", "constraints"],
    "additionalProperties": False,
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def schema_for(request):
    """Declared envelope for this request; derived only from its public grammar."""
    grammar = request.get("grammar") if type(request) is dict else None
    return RELATIONS if type(grammar) is dict and grammar.get("kind") == "relations" else NUMERIC


def start(schema):
    properties = dict(schema.get("properties", {}))
    required = tuple(schema.get("required", ()))
    return ((("root", properties, required),), False)


def complete(state):
    frames, done = state
    return not frames and done


def parse_ok(schema, text):
    state = start(schema)
    for byte in text.encode("utf-8"):
        state = advance(state, byte)
        if state is None:
            return False
    return complete(state)


def _finish_value(frames, done):
    if not frames:
        return None
    top = frames[-1]
    if top[0] == "obj" and top[1] == "value":
        return (frames[:-1] + (("obj", "comma_or_end", top[2], top[3], top[4]),), done)
    if top[0] == "arr" and top[1] == "value_or_end":
        return (frames[:-1] + (("arr", "comma_or_end"),), done)
    return None


def _close_object(frames, done):
    top = frames[-1]
    if top[2] is not None and not set(top[4]) <= set(top[3]):
        return None
    if len(frames) == 1:
        return ((), True)
    return _finish_value(frames[:-1], done)


def _close_array(frames, done):
    if len(frames) == 1:
        return None
    return _finish_value(frames[:-1], done)


def _literal(frames, done, ch, word):
    if word is None or ch != word[0]:
        return None
    if len(word) == 1:
        return _finish_value(frames, done)
    return (frames + (("lit", word, 1),), done)


def _number(frames, done, ch, integer=False):
    if ch == ord("-"):
        return (frames + (("num", "minus", integer, False),), done)
    if ord("0") <= ch <= ord("9"):
        return (frames + (("num", "int", integer, ch == ord("0")),), done)
    return None


def _number_end(frames, done, ch):
    updated = _finish_value(frames[:-1], done)
    return None if updated is None else advance(updated, ch)


def _open_value(frames, done, ch, kind):
    if type(kind) is dict:
        if "enum" in kind:
            if ch != ord('"'):
                return None
            return (frames + (("str", "value", False, 0, tuple(kind["enum"]), b""),), done)
        kind = kind.get("type")
    if kind == "object":
        return (frames + (("obj", "key_or_end", None, (), ()),), done) if ch == ord("{") else None
    if kind == "array":
        return (frames + (("arr", "value_or_end"),), done) if ch == ord("[") else None
    if kind == "string":
        if ch != ord('"'):
            return None
        return (frames + (("str", "value", False, 0, None, b""),), done)
    if kind == "integer":
        return _number(frames, done, ch, integer=True)
    if kind == "number":
        return _number(frames, done, ch, integer=False)
    if kind == "boolean":
        return _literal(frames, done, ch, b"true" if ch == ord("t") else
                        b"false" if ch == ord("f") else None)
    if kind == "null":
        return _literal(frames, done, ch, b"null")
    return None


def _generic_value(frames, done, ch):
    if ch == ord("{"):
        return (frames + (("obj", "key_or_end", None, (), ()),), done)
    if ch == ord("["):
        return (frames + (("arr", "value_or_end"),), done)
    if ch == ord('"'):
        return (frames + (("str", "value", False, 0, None, b""),), done)
    if ch in (ord("t"), ord("f")):
        return _literal(frames, done, ch, b"true" if ch == ord("t") else b"false")
    if ch == ord("n"):
        return _literal(frames, done, ch, b"null")
    if ch == ord("-") or ord("0") <= ch <= ord("9"):
        return _number(frames, done, ch)
    return None


def _string_step(frames, done, ch):
    top = frames[-1]
    role, escape, remaining, enum, buf = top[1], top[2], top[3], top[4], top[5]
    if remaining:
        if not (ord("0") <= ch <= ord("9") or ord("a") <= ch <= ord("f")
                or ord("A") <= ch <= ord("F")):
            return None
        return (frames[:-1] + (("str", role, False, remaining - 1, enum, buf),), done)
    if escape:
        if ch in b'"\\/bfnrt':
            return (frames[:-1] + (("str", role, False, 0, enum, buf + b"x"),), done)
        if ch == ord("u"):
            return (frames[:-1] + (("str", role, False, 4, enum, buf + b"x"),), done)
        return None
    if ch == ord('"'):
        if role == "key":
            if len(frames) < 2:
                return None
            parent = frames[-2]
            if parent[0] != "obj" or parent[1] != "key_or_end":
                return None
            text = buf.decode("ascii")
            properties, seen = parent[2], parent[3]
            if properties is not None and text not in properties:
                return None
            if text in seen:
                return None
            return (frames[:-2] + (("obj", "colon", properties, seen + (text,), parent[4]),), done)
        if enum is not None and buf.decode("ascii") not in enum:
            return None
        return _finish_value(frames[:-1], done)
    if ch == ord("\\"):
        return (frames[:-1] + (("str", role, True, 0, enum, buf),), done)
    if ch < 0x20:
        return None
    if len(buf) > MAX_STRING:
        return None
    grown = buf + bytes((ch,))
    if enum is not None and not any(value.startswith(grown.decode("ascii")) for value in enum):
        return None
    if role == "key" and len(frames) >= 2 and frames[-2][2] is not None:
        # The mask must exclude key text that no declared key can complete.
        try:
            prefix = grown.decode("ascii")
        except UnicodeDecodeError:
            return None
        unseen = [name for name in frames[-2][2] if name not in frames[-2][3]]
        if not any(name.startswith(prefix) for name in unseen):
            return None
    return (frames[:-1] + (("str", role, False, 0, enum, grown),), done)


def _number_step(frames, done, ch):
    top = frames[-1]
    phase, integer, zero = top[1], top[2], top[3]
    digit = ord("0") <= ch <= ord("9")
    if phase == "minus":
        if not digit:
            return None
        return (frames[:-1] + (("num", "int", integer, ch == ord("0")),), done)
    if phase == "int":
        if digit:
            if zero:
                return None
            return (frames[:-1] + (("num", "int", integer, False),), done)
        if not integer and ch == ord("."):
            return (frames[:-1] + (("num", "frac", integer, False),), done)
        if not integer and ch in (ord("e"), ord("E")):
            return (frames[:-1] + (("num", "exp_start", integer, False),), done)
        return _number_end(frames, done, ch)
    if phase == "frac":
        if digit:
            return (frames[:-1] + (("num", "frac", integer, False),), done)
        if ch in (ord("e"), ord("E")):
            return (frames[:-1] + (("num", "exp_start", integer, False),), done)
        return _number_end(frames, done, ch)
    if phase == "exp_start":
        if ch in (ord("+"), ord("-")):
            return (frames[:-1] + (("num", "exp_sign", integer, False),), done)
        return (frames[:-1] + (("num", "exp", integer, False),), done) if digit else None
    if phase == "exp_sign":
        return (frames[:-1] + (("num", "exp", integer, False),), done) if digit else None
    if phase == "exp":
        return ((frames[:-1] + (("num", "exp", integer, False),), done) if digit
                else _number_end(frames, done, ch))
    return None


def advance(state, ch):
    """Return the next state, or None when this byte cannot continue the envelope."""
    frames, done = state
    if frames:
        kind = frames[-1][0]
        if kind == "str":
            return _string_step(frames, done, ch)
        if kind == "lit":
            top = frames[-1]
            if ch != top[1][top[2]]:
                return None
            if top[2] + 1 == len(top[1]):
                return _finish_value(frames[:-1], done)
            return (frames[:-1] + (("lit", top[1], top[2] + 1),), done)
        if kind == "num":
            return _number_step(frames, done, ch)
    if done:
        return state if ch in WS else None
    if ch in WS:
        return state
    if not frames:
        return None
    top = frames[-1]
    if top[0] == "root":
        if ch != ord("{"):
            return None
        return (frames[:-1] + (("obj", "key_or_end", top[1], (), top[2]),), done)
    if top[0] == "obj":
        phase = top[1]
        if phase == "key_or_end":
            if ch == ord('"'):
                return (frames + (("str", "key", False, 0, None, b""),), done)
            if ch == ord("}"):
                return _close_object(frames, done)
            return None
        if phase == "colon":
            if ch != ord(":"):
                return None
            return (frames[:-1] + (("obj", "value", top[2], top[3], top[4]),), done)
        if phase == "value":
            if top[2] is None:
                return _generic_value(frames, done, ch)
            return _open_value(frames, done, ch, top[2][top[3][-1]])
        if phase == "comma_or_end":
            if ch == ord(","):
                return (frames[:-1] + (("obj", "key_or_end", top[2], top[3], top[4]),), done)
            if ch == ord("}"):
                return _close_object(frames, done)
            return None
    if top[0] == "arr":
        if top[1] == "value_or_end":
            if ch == ord("]"):
                return _close_array(frames, done)
            return _generic_value(frames, done, ch)
        if top[1] == "comma_or_end":
            if ch == ord(","):
                return (frames[:-1] + (("arr", "value_or_end"),), done)
            if ch == ord("]"):
                return _close_array(frames, done)
            return None
    return None


def trie(pieces):
    root = {}
    for token_id, piece in pieces.items():
        if not piece:
            continue
        node = root
        for byte in piece:
            node = node.setdefault(byte, {})
        node.setdefault(None, []).append(int(token_id))
    return root


class Constraint:
    """A declared envelope plus the token table that can stay inside it."""

    def __init__(self, schema, pieces=None, eos_ids=(), table=None):
        self.schema = json.loads(canonical(schema))
        self.schema_sha256 = hashlib.sha256(canonical(self.schema).encode()).hexdigest()
        self.eos_ids = tuple(sorted(int(token) for token in eos_ids))
        self._root = trie(pieces or {}) if table is None else table
        self.digest = hashlib.sha256(canonical(
            {"id": ID, "schema_sha256": self.schema_sha256}).encode()).hexdigest()

    def describe(self):
        return {"id": ID, "schema": self.schema, "schema_sha256": self.schema_sha256,
                "digest": self.digest}

    def allowed(self, text):
        """Sorted token IDs that keep the text a prefix of some admitted document."""
        state = start(self.schema)
        for byte in text.encode("utf-8"):
            state = advance(state, byte)
            if state is None:
                return []
        result = []

        def walk(node, current):
            for byte, child in node.items():
                if byte is None:
                    continue
                nxt = advance(current, byte)
                if nxt is None:
                    continue
                if None in child:
                    result.extend(child[None])
                walk(child, nxt)

        walk(self._root, state)
        if complete(state):
            result.extend(self.eos_ids)
        return sorted(set(result))
