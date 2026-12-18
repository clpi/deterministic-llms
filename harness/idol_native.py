"""Execute the checked-in Idol selector as a pure Wasm library.

The host supplies observed, quantized logits and named-axis feature values.
The compiled Idol program owns score accumulation, the complete vocabulary
scan, both stable extrema, and their exact integer margin. It never invokes
the model or a host callback. See native/idol/README.md for the ABI and pins.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import threading

import numpy as np


RUNTIME_VERSION = "51.0.0"
MAX_TOKENS = 1 << 20
MAX_AXES = 64
MAX_CELLS = 1 << 24
BASE_LIMIT = 1 << 40
AXIS_LIMIT = 1 << 20
ABI = "prlm.idol-selector.i64.v1"
IMPORTS = {"fd_write", "proc_exit", "fd_read", "args_sizes_get", "args_get"}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _integers(value, dimensions, label, limit):
    array = np.asarray(value)
    if array.dtype.kind != "i" or array.dtype.itemsize != 8 or array.ndim != dimensions:
        raise ValueError(label + " must be a signed int64 array of the declared rank")
    if array.size and (int(array.min()) < -limit or int(array.max()) > limit):
        raise ValueError(label + " exceeds the checked integer envelope")
    return np.ascontiguousarray(array, dtype="<i8")


class Selector:
    """One reusable, serialized Wasmtime instance; root is the repository root."""

    def __init__(self, root=None):
        try:
            import wasmtime
        except ImportError as error:
            raise RuntimeError("install wasmtime==" + RUNTIME_VERSION + " to execute Idol selection") from error
        if importlib.metadata.version("wasmtime") != RUNTIME_VERSION:
            raise RuntimeError("Idol selection requires wasmtime==" + RUNTIME_VERSION)
        directory = (Path(root) if root is not None else Path(__file__).resolve().parents[1]) / "native" / "idol"
        record_bytes = (directory / "SOURCE.json").read_bytes()
        record = json.loads(record_bytes)
        if record.get("schema") != "prlm.idol-selector-build.v1" or record.get("abi", {}).get("name") != ABI:
            raise ValueError("unsupported Idol selector build record")
        source = (directory / "select.id").read_bytes()
        binary = (directory / "select.wasm").read_bytes()
        if (_sha256(source) != record["source"]["sha256"]
                or _sha256(binary) != record["artifact"]["sha256"]
                or len(binary) != record["artifact"]["size_bytes"]):
            raise ValueError("Idol selector source or artifact differs from its build record")
        if record["runtime"] != {"package": "wasmtime", "version": RUNTIME_VERSION}:
            raise ValueError("Idol selector runtime pin differs")
        engine = wasmtime.Engine()
        self._store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, binary)
        imports = []
        observed = set()
        for item in module.imports:
            if (item.module != "wasi_snapshot_preview1" or item.name not in IMPORTS
                    or not isinstance(item.type, wasmtime.FuncType) or item.name in observed):
                raise ValueError("unexpected Idol selector import")
            observed.add(item.name)

            def denied(*_, name=item.name):
                raise wasmtime.Trap("pure Idol selector attempted host function " + name)

            imports.append(wasmtime.Func(self._store, item.type, denied))
        if observed != IMPORTS:
            raise ValueError("Idol selector import inventory differs")
        instance = wasmtime.Instance(self._store, module, imports)
        exports = instance.exports(self._store)
        if set(exports) != {"memory", "idol_select__select"}:
            raise ValueError("Idol selector export inventory differs")
        self._memory = exports["memory"]
        self._select = exports["idol_select__select"]
        self._offset = self._memory.data_len(self._store)
        self._capacity = 0
        self._lock = threading.Lock()
        self._identity = {
            "abi": ABI,
            "source_sha256": _sha256(source),
            "wasm_sha256": _sha256(binary),
            "build_record_sha256": _sha256(record_bytes),
            "compiler_sha256": record["compiler"]["sha256"],
            "compiler_source_repository": record["compiler"]["source_repository"],
            "compiler_observed_checkout_head": record["compiler"]["observed_checkout_head"],
            "compiler_source_binary_mapping": record["compiler"]["source_binary_mapping"],
            "engine": "wasmtime",
            "engine_version": RUNTIME_VERSION,
            "execution": "compiled Idol WebAssembly; complete integer vocabulary scan",
        }

    @property
    def identity(self):
        return dict(self._identity)

    def select(self, base, features, weights):
        base = _integers(base, 1, "base", BASE_LIMIT)
        features = _integers(features, 2, "features", AXIS_LIMIT)
        weights = _integers(weights, 1, "weights", AXIS_LIMIT)
        count, axes = base.size, weights.size
        if not 1 <= count <= MAX_TOKENS or axes > MAX_AXES:
            raise ValueError("selector vocabulary or axis count exceeds the declared envelope")
        if features.shape != (count, axes):
            raise ValueError("features must contain one row per token and one column per weight")
        if count + features.size + axes > MAX_CELLS:
            raise ValueError("selector inputs exceed the bounded memory envelope")
        # |score| <= 2^40 + 64*2^20*2^20 = 65*2^40.
        # A margin is at most 130*2^40, strictly below the signed i64 bound.
        needed = base.nbytes + features.nbytes + weights.nbytes + 6 * 8
        with self._lock:
            if needed > self._capacity:
                pages = (needed - self._capacity + 65535) // 65536
                self._memory.grow(self._store, pages)
                self._capacity += pages * 65536
            offset = self._offset
            pointers = []
            for array in (base, features, weights):
                pointers.append(offset)
                if array.nbytes:
                    self._memory.write(self._store, array.tobytes(), offset)
                offset += array.nbytes
            status = self._select(self._store, *pointers, int(count), int(axes), offset)
            if status != 0:
                raise ValueError("compiled Idol selector refused input with status " + str(status))
            output = np.frombuffer(bytes(self._memory.read(self._store, offset, offset + 48)), dtype="<i8")
        token, score, runner, rival, margin, visited = map(int, output)
        if not (0 <= token < count and visited == count and -1 <= runner < count and runner != token):
            raise RuntimeError("compiled Idol selector returned an invalid result shape")
        if (count == 1) != (runner == -1) or (count > 1 and (score - rival != margin or margin < 0)):
            raise RuntimeError("compiled Idol selector returned an invalid margin")
        return {"token": token, "score": score,
                "runner_up_token": None if runner == -1 else runner,
                "runner_up_score": None if runner == -1 else rival,
                "margin": None if runner == -1 else margin,
                "unique": runner == -1 or margin > 0, "visited": visited}
