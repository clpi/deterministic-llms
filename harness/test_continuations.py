"""CPU-only dense controls for retrieval, normalization, causality and live inference."""

import copy
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from collect_continuations import extract, sparse
from continuation_field import field, measure
from continuation_index import DEPTHS, WIDTH, Index
from continuation_runtime import (
    WINDOW,
    Continuation,
    aggregate,
    corrections,
    guard,
)
from fit_continuations import Partition, fit, validate
from score_continuations import evaluate
from source_panels import manifest, verify
from test_transport_activation import models


def fixture():
    return {
        "params": {
            k: (torch.randn(n) * 0.05).tolist()
            for k, n in (("local", 38), ("external", 44), ("joint", 59))
        },
        "cache": [0.1, 0.2],
    }


class Continuations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.memory = Index([[0, 2, 3, 4, 1, 1, 5, 7], [3, 2, 3, 4, 1, 1, 6, 7]])
        self.words = [0, 2, 3, 4, 1, 1, 6, 7, 4, 3, 4, 5, 2, 6, 7, 3, 4]

    def test_index(self):
        self.assertEqual(self.memory.query([7])[0], {})
        self.assertEqual(self.memory.query([99, 99]), ({}, (0.0, 0.0, 0.0, 0.0)))
        choices, _ = self.memory.query([1, 1])
        self.assertAlmostEqual(sum(x[0] for x in choices.values()), 1.0)
        self.assertGreater(choices[5][0], choices[1][0])
        self.assertAlmostEqual(choices[5][0], choices[6][0])
        longer, _ = self.memory.query([0, 2, 3, 4, 1, 1])
        self.assertGreater(longer[5][0], longer[6][0])
        with self.assertRaises(ValueError):
            Index([[-1, 2]])
        bad = copy.deepcopy(manifest())
        first = next(iter(bad["fit"]))
        bad["fit"][first] = next(iter(bad["memory"].values()))
        with self.assertRaises(ValueError):
            verify(bad)

    def test_compiled_index(self):
        # Include both sides of the byte boundary, plus a frequent context
        # with more distinct successors than the index width.
        alphabet = [0, 1, 255, 256, 511, 40001]
        rows = [[t for j in range(150) for t in (k, j % 31)] for k in alphabet]
        rows.extend([alphabet * 50, [0] * 300, list(reversed(alphabet)) * 50])
        index = Index(rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.npz"
            index.save(path, "reference")
            saved = Index.load(path, "reference")
            with self.assertRaises(ValueError):
                Index.load(path, "other")
            import numpy as np

            for query in [r[:end] for r in rows for end in (1, 3, 8, 27)]:
                stem = (np.asarray(query[-DEPTHS[-1] :][::-1]) + 1).astype(">u4").tobytes()
                control = []
                for depth in DEPTHS:
                    if depth > len(query):
                        break
                    counts = Counter(
                        doc[j]
                        for doc in rows
                        for j in range(depth, len(doc))
                        if doc[j - depth : j] == query[-depth:]
                    )
                    if counts:
                        top = sorted(counts.items(), key=lambda p: (-p[1], p[0]))[:WIDTH]
                        control.append((depth, sum(counts.values()), len(counts), top))
                self.assertEqual(saved._lookup(stem), control)
                self.assertEqual(index.query(query), saved.query(query))

    def test_sparse_outside_and_ties(self):
        ids = torch.tensor([4, 1, 2, 6, 1, 3])
        logp = torch.zeros(6, 73).log_softmax(-1)
        d = sparse(logp, ids, 0, self.memory)
        target = torch.tensor([0, 4, 72, 71, 9, 16])
        d.update(target=target, truth=logp.gather(1, target[:, None]).flatten())
        self.assertTrue((d["columns"][:, 0] == 0).all())
        for delta in [
            torch.zeros_like(d["base"]),
            torch.full_like(d["base"], -4.0),
            torch.randn_like(d["base"]),
        ]:
            i, j = d["valid"].nonzero(as_tuple=True)
            full = logp.double()
            full[i, d["columns"][i, j]] += delta[i, j].double()
            loss, chosen = measure(d, delta)
            torch.testing.assert_close(chosen, full.argmax(-1))
            torch.testing.assert_close(
                loss,
                -full.log_softmax(-1).gather(1, target[:, None]).flatten(),
                atol=1e-6,
                rtol=1e-6,
            )

    def test_sparse_live_and_causal(self):
        for model in models():
            params = fixture()
            seq = self.words
            start = 4
            d = extract(model, seq, start, self.memory)
            evaluate(d, params)
            shifts = corrections(d, params)
            shifts["hedge"] = aggregate(d, shifts)
            shifts["protected"] = guard(d, shifts["joint"])
            base = (
                model(torch.tensor([seq[:-1]]), use_cache=False)
                .logits[0, start:]
                .float()
                .log_softmax(-1)
            )
            alt = extract(model, seq[:10] + [36] * 7, start, self.memory)
            changed = corrections(alt, params)
            changed["hedge"] = aggregate(alt, changed)
            for mode in ("joint", "hedge", "protected"):
                stream = Continuation(model, self.memory, params, mode)
                actual = [stream.extend(seq[: start + 1])]
                for token in seq[start + 1 : -1]:
                    actual.append(stream.step(token))
                dense = base.double()
                i, j = d["valid"].nonzero(as_tuple=True)
                dense[i, d["columns"][i, j]] += shifts[mode][i, j]
                reference = dense.log_softmax(1)
                torch.testing.assert_close(torch.stack(actual), reference, atol=5e-5, rtol=5e-5)
                if mode != "protected":
                    for t in range(10 - start):
                        torch.testing.assert_close(
                            d["columns"][t, d["valid"][t]], alt["columns"][t, alt["valid"][t]]
                        )
                        torch.testing.assert_close(
                            shifts[mode][t, d["valid"][t]], changed[mode][t, alt["valid"][t]]
                        )
                with self.assertRaises(ValueError):
                    stream.extend([2])
                with self.assertRaises(ValueError):
                    stream.step(-1)

    def test_one_token(self):
        model = next(models())
        d = extract(model, [0, 3], 0, self.memory)
        self.assertEqual(field(d)["geometry"].shape[-1], 15)
        for mode in ("joint", "hedge", "protected"):
            stream = Continuation(model, self.memory, fixture(), mode)
            logp = stream.extend([0])
            self.assertLess(abs(float(logp.logsumexp(0))), 1e-7)

    def test_rolling_context(self):
        # Force different KV chunk boundaries across the first eviction.
        model = next(models())
        params = fixture()
        seq = (self.words * 25)[: WINDOW + 4]
        full = Continuation(model, self.memory, params)
        chunked = Continuation(model, self.memory, params)
        expected = full.extend(seq)
        chunked.extend(seq[: WINDOW - 2])
        for token in seq[WINDOW - 2 :]:
            actual = chunked.step(token)
        self.assertEqual(chunked.ids, seq[-WINDOW:])
        self.assertEqual(len(chunked.loss), WINDOW - 1)
        self.assertEqual(chunked.h.shape[1], WINDOW)
        torch.testing.assert_close(expected, actual, atol=5e-5, rtol=5e-5)

    def test_invalid_fit(self):
        for value in (float("inf"), float("nan")):
            bad = fixture()
            bad["params"]["joint"][1] = value
            with self.assertRaises(ValueError):
                validate(bad)
        for cache in ([0.9, 0.2], [0.1, -0.1]):
            with self.assertRaises(ValueError):
                validate(dict(fixture(), cache=cache))

    def test_conditional_fit(self):
        x = torch.tensor([[1.0], [0.0]]).repeat(10, 1)
        group = torch.arange(10).repeat_interleave(2)
        base = torch.full((20,), 0.25).log()
        tail = torch.full((10,), 0.5, dtype=torch.double)
        correct = torch.tensor([True, False] * 10)
        theta = fit(x, Partition(group, base, tail, correct), ridge=0.5)
        self.assertGreater(theta[0], 0)
        with self.assertRaises(ValueError):
            fit(x, Partition(group, base, tail, correct), ridge=0)

    def test_report(self):
        from continuation_evidence import read, validate
        from report_continuations import DEST, render

        self.assertEqual(render(), (DEST / "RESULTS.md").read_text())
        rows = read(DEST / "gpt2-sympy.json")["rows"]
        rows[0]["hedge"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "mixture"):
            validate(rows)


if __name__ == "__main__":
    unittest.main()
