"""Independent integer oracle and adversarial controls for compiled Idol selection."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import idol_native as I


def oracle(base, features, weights):
    # Python integers deliberately do not share the kernel's fixed-width
    # arithmetic. Sorting independently specifies both stable extrema.
    scores = [int(value) + sum(int(f) * int(w) for f, w in zip(row, weights))
              for value, row in zip(base, features)]
    order = sorted(range(len(scores)), key=lambda token: (-scores[token], token))
    token = order[0]
    runner = order[1] if len(order) > 1 else None
    margin = None if runner is None else scores[token] - scores[runner]
    return {"token": token, "score": scores[token], "runner_up_token": runner,
            "runner_up_score": None if runner is None else scores[runner],
            "margin": margin, "unique": runner is None or margin > 0, "visited": len(base)}


class IdolNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = I.Selector()

    def check(self, base, features, weights):
        self.assertEqual(self.selector.select(base, features, weights), oracle(base, features, weights))

    def test_compiled_nested_loops_match_independent_integer_oracle(self):
        random = np.random.default_rng(20261207)
        for count in (1, 2, 3, 17, 257, 4097):
            for axes in (0, 1, 3, 8, 64):
                with self.subTest(count=count, axes=axes):
                    self.check(random.integers(-1000, 1001, count, dtype=np.int64),
                               random.integers(-9, 10, (count, axes), dtype=np.int64),
                               random.integers(-31, 32, axes, dtype=np.int64))

    def test_ties_and_reranking_preserve_lowest_token_ids(self):
        base = np.array([9, 7, 9, 8], dtype=np.int64)
        features = np.array([[0, 1], [3, 0], [0, 1], [1, 0]], dtype=np.int64)
        for weights in ([0, 0], [1, 0], [0, 1], [-1, -1], [2, 0]):
            self.check(base, features, np.array(weights, dtype=np.int64))
        tied = self.selector.select(base, features, np.zeros(2, dtype=np.int64))
        self.assertEqual((tied["token"], tied["runner_up_token"], tied["margin"], tied["unique"]), (0, 2, 0, False))

    def test_single_candidate_has_no_fabricated_rival_or_margin(self):
        result = self.selector.select(np.array([-7], dtype=np.int64), np.zeros((1, 0), dtype=np.int64),
                                      np.zeros(0, dtype=np.int64))
        self.assertEqual(result, {"token": 0, "score": -7, "runner_up_token": None,
                                 "runner_up_score": None, "margin": None, "unique": True, "visited": 1})

    def test_extreme_accepted_values_do_not_overflow(self):
        base = np.array([I.BASE_LIMIT, -I.BASE_LIMIT, I.BASE_LIMIT], dtype=np.int64)
        features = np.full((3, I.MAX_AXES), I.AXIS_LIMIT, dtype=np.int64)
        features[1] *= -1
        self.check(base, features, np.full(I.MAX_AXES, I.AXIS_LIMIT, dtype=np.int64))
        self.check(base, features, np.full(I.MAX_AXES, -I.AXIS_LIMIT, dtype=np.int64))

    def test_rejects_overflow_shape_type_and_empty_input(self):
        base = np.array([0, 1], dtype=np.int64)
        features = np.ones((2, 1), dtype=np.int64)
        weights = np.ones(1, dtype=np.int64)
        invalid = [
            (base.astype(float), features, weights),
            (base.astype(np.uint64), features, weights),
            (base.astype(np.int32), features, weights),
            (base, features.astype(float), weights),
            (base, features, weights.astype(float)),
            (base.reshape(1, 2), features, weights),
            (base, features[:, 0], weights),
            (base, features, weights.reshape(1, 1)),
            (base, features[:1], weights),
            (np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.int64), weights),
            (np.array([I.BASE_LIMIT + 1, 0], dtype=np.int64), features, weights),
            (np.array([-(1 << 63), 0], dtype=np.int64), features, weights),
            (base, np.full((2, 1), I.AXIS_LIMIT + 1, dtype=np.int64), weights),
            (base, features, np.array([-I.AXIS_LIMIT - 1], dtype=np.int64)),
            (base, np.zeros((2, 65), dtype=np.int64), np.zeros(65, dtype=np.int64)),
        ]
        for args in invalid:
            with self.subTest(args=[(a.shape, str(a.dtype)) for a in args]):
                with self.assertRaises(ValueError):
                    self.selector.select(*args)

    def test_memory_reused_and_endian_stride_inputs_preserved(self):
        base = np.arange(100, dtype=">i8")[::2]
        features = np.arange(300, dtype="<i8").reshape(100, 3)[::2, ::-1]
        weights = np.array([-2, 1, 3], dtype=">i8")
        self.check(base, features, weights)
        pages = self.selector._memory.size(self.selector._store)
        for _ in range(5):
            self.check(base, features, weights)
        self.assertEqual(pages, self.selector._memory.size(self.selector._store))

    def test_reusable_instance_serializes_concurrent_calls(self):
        def trial(seed):
            random = np.random.default_rng(seed)
            base = random.integers(-100, 101, 31, dtype=np.int64)
            features = random.integers(-9, 10, (31, 4), dtype=np.int64)
            weights = random.integers(-31, 32, 4, dtype=np.int64)
            return self.selector.select(base, features, weights), oracle(base, features, weights)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for actual, expected in pool.map(trial, range(16)):
                self.assertEqual(actual, expected)

    def test_artifact_and_source_mutation_are_rejected(self):
        original = Path(I.__file__).resolve().parents[1] / "native" / "idol"
        for filename in ("select.id", "select.wasm"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "native" / "idol"
                destination.mkdir(parents=True)
                for name in ("select.id", "select.wasm", "SOURCE.json"):
                    data = (original / name).read_bytes()
                    (destination / name).write_bytes(data + b"\n" if name == filename else data)
                with self.assertRaisesRegex(ValueError, "differs from its build record"):
                    I.Selector(directory)

    def test_identity_is_pinned_and_detached(self):
        identity = self.selector.identity
        self.assertEqual(identity["engine_version"], I.RUNTIME_VERSION)
        self.assertEqual(identity["abi"], I.ABI)
        for name in ("source_sha256", "wasm_sha256", "compiler_sha256", "build_record_sha256"):
            self.assertRegex(identity[name], "^[0-9a-f]{64}$")
        json.dumps(identity)
        identity["wasm_sha256"] = "forged"
        self.assertNotEqual(self.selector.identity["wasm_sha256"], "forged")


if __name__ == "__main__":
    unittest.main()
