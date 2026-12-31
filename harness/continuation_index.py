"""Document-bounded, exact suffix retrieval with deterministic backoff."""

import bisect
import math
from collections import Counter
from functools import lru_cache
from hashlib import sha256

import numpy as np

DEPTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
WIDTH = 16


class Index:
    """Sort reversed contexts once. Neither hashes nor approximate matches decide equality."""

    def __init__(self, sequences):
        depth = DEPTHS[-1]
        blocks = []
        positions = []
        size = 0
        for ids in sequences:
            if len(ids) < 2:
                continue
            values = np.asarray(ids, dtype=np.int64)
            if values.ndim != 1 or values.min() < 0 or values.max() >= 2**31:
                raise ValueError("bad reference tokens")
            # The successor precedes its reversed context. Zero cannot be a token.
            if size + len(ids) + depth >= 2**32:
                raise ValueError("reference tape exceeds 32-bit offset space")
            blocks.append(np.pad(values[::-1] + 1, (0, depth)))
            positions.append(np.arange(size, size + len(ids) - 1, dtype=np.uint32))
            size += len(ids) + depth
        if not positions:
            raise ValueError("empty memory")
        tape = np.concatenate(blocks).astype(">u4")
        offsets = np.concatenate(positions)
        # Fixed-width byte comparison implements exact lexicographic order.
        windows = np.lib.stride_tricks.sliding_window_view(tape[1:], depth)
        stems = windows.view(f"V{4 * depth}").reshape(-1)
        offsets = offsets[np.argsort(stems[offsets])]
        self._install(tape.tobytes(), offsets)

    def _install(self, raw, offsets):
        self.raw = raw
        self.tape = np.frombuffer(raw, dtype=">u4")
        self.offsets = offsets
        counts = np.unique(self.tape, return_counts=True)
        self.unigram = Counter({int(i) - 1: int(n) for i, n in zip(*counts) if i})
        self.size = sum(self.unigram.values())
        self.stats = lru_cache(8192)(self._stats)

    def save(self, path, binding):
        digest = sha256(self.raw + self.offsets.tobytes() + binding.encode()).hexdigest()
        with path.open("xb") as f:
            np.savez(f, tape=self.tape, offsets=self.offsets, digest=digest)

    @classmethod
    def load(cls, path, binding):
        with np.load(path, allow_pickle=False) as data:
            tape, offsets = data["tape"], data["offsets"]
            raw = tape.tobytes()
            if tape.dtype != np.dtype(">u4") or tape.ndim != 1:
                raise ValueError("invalid token tape")
            if offsets.dtype != np.uint32 or offsets.ndim != 1 or not len(offsets):
                raise ValueError("invalid offset table")
            if int(offsets.max()) + DEPTHS[-1] >= len(tape):
                raise ValueError("invalid context offset")
            expected = sha256(raw + offsets.tobytes() + binding.encode()).hexdigest()
            if data["digest"].item() != expected:
                raise ValueError("inconsistent reference index")
            obj = cls.__new__(cls)
            obj._install(raw, offsets)
            return obj

    def __getitem__(self, i):
        pos = 4 * (int(self.offsets[i]) + 1)
        return self.raw[pos : pos + 4 * DEPTHS[-1]]

    def _stats(self, lo, hi):
        values = self.tape[self.offsets[lo:hi]]
        if hi - lo > 128:
            counts = {int(i) - 1: int(n) for i, n in zip(*np.unique(values, return_counts=True))}
        else:
            counts = Counter(int(x) - 1 for x in values)
        top = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:WIDTH]
        return len(counts), top

    def _lookup(self, prefix):
        lo, hi = 0, len(self.offsets)
        levels = []
        for d in DEPTHS:
            if d * 4 > len(prefix):
                break
            stem = prefix[: d * 4]
            lo = bisect.bisect_left(self, stem, lo, hi)
            hi = bisect.bisect_left(self, stem + b"\xff", lo, hi)
            if lo == hi:
                break
            types, top = self.stats(lo, hi)
            levels.append((d, hi - lo, types, top))
        return levels

    def query(self, tokens):
        """Use only supplied prefix IDs. Wider matches update the same probability table."""
        key = np.asarray(tokens[-DEPTHS[-1] :][::-1], dtype=np.int64)
        if key.ndim != 1 or not len(key) or key.min() < 0 or key.max() >= 2**31:
            raise ValueError("bad prefix")
        levels = self._lookup((key + 1).astype(">u4").tobytes())
        mass = {}
        support = {}
        if not levels:
            return {}, (0.0, 0.0, 0.0, 0.0)
        for depth, n, types, items in levels:
            alpha = n / (n + types)
            for token in mass:
                mass[token] *= 1 - alpha
            for token, count in items:
                mass[token] = mass.get(token, 0.0) + alpha * count / n
                support[token] = (math.log1p(depth), math.log1p(count), count / n)
        top = sorted(mass, key=lambda t: (-mass[t], t))[:WIDTH]
        normal = sum(mass[t] for t in top)
        prior = {t: (mass[t] / normal, *support[t]) for t in top}
        return prior, (math.log1p(depth), math.log1p(n), math.log1p(types), items[0][1] / n)
