"""Publication trust boundaries; scientific engines have their own tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import analyze_idol_hf as A
import verify_idol_publication as P


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="idol-publication-test-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def declaration(self):
        datasets = {}
        for name in ("gsm8k", "math"):
            path = self.root / "datasets" / (name + ".data")
            path.parent.mkdir(exist_ok=True)
            path.write_text(name)
            datasets[name] = {"path": path.relative_to(self.root).as_posix(), "sha256": A.file_hash(path)}
        write(self.root / "evidence/MANIFEST.json", {})
        value = {"schema": "prlm.idol-hf-publication.v1", "datasets": datasets,
                 "runs": [{"id": "smoke-v3", "phase": "smoke", "source_sha": "a" * 40,
                           "contract_sha256": "b" * 64, "manifest_sha256": "c" * 64,
                           "evidence_path": "evidence"}]}
        write(self.root / "PUBLICATION.json", value)
        return value

    def analysis(self):
        bundle = self.root / "bundle"
        bundle.mkdir()
        (bundle / "original.json").write_bytes(b'{"retained":true}\n')
        inputs = A.tree_identity(bundle)
        provenance = {"inputs": inputs, "inputs_sha256": A.value_hash(inputs),
                      "analysis_code": {}, "analysis_code_sha256": A.value_hash({})}
        outputs = {name: {"fixture": name} for name in A.OUTPUTS}
        A.write_outputs(self.root / "analysis", outputs, provenance)

    def lean_sources(self, *, additional_root=True):
        historical = ("import Lake\nopen Lake DSL\n\npackage prlm\n\nlean_lib Prlm where\n"
                      "  roots := #[`Prlm.Core, `Prlm.AlgoSearch, `Prlm.Sparse, `Prlm.Robust]\n\n"
                      "@[default_target]\nlean_exe prlm where\n  root := `Main\n").encode()
        current = (historical.replace(b"`Prlm.Robust]", b"`Prlm.Robust, `Prlm.ExecutableLearning]")
                   if additional_root else historical)
        (self.root / "lakefile.lean").write_bytes(current)
        retained = {name: A.V.sha(name.encode())
                    for name in P.SELECTOR_LEAN_SOURCES | {"lean-toolchain"}}
        retained["lakefile.lean"] = A.V.sha(historical)
        snapshot = {**retained, "lakefile.lean": A.V.sha(current)}
        return snapshot, retained

    def test_semantic_counts_types_and_hashes_are_exact_with_only_tiny_float_tolerance(self):
        P.same({"count": 16, "correct": True, "hash": "a" * 64, "interval": [0.1]},
               {"count": 16, "correct": True, "hash": "a" * 64, "interval": [0.1 + 1e-15]})
        for actual, stored in ((16, 15), (True, 1), ("a" * 64, "b" * 64), ([0.1], [0.100001]),
                               ({"one": 1}, {"one": 1, "hidden": 2}), (float("nan"), float("nan"))):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                P.same(actual, stored)

    def test_only_signature_rendering_is_excluded_from_judgment_semantics(self):
        recorded = {"judgments": {"run": False}, "scorer": {"math": {"versions": A.MATH_PINS,
                    "parse_signature": "Python3.11 rendering", "verify_signature": "other rendering"}}}
        recalculated = deepcopy(recorded)
        recalculated["scorer"]["math"]["parse_signature"] = "Python3.13 rendering"
        P.same(P.semantic_judgments(recorded), P.semantic_judgments(recalculated))
        recalculated["judgments"]["run"] = True
        with self.assertRaises(ValueError):
            P.same(P.semantic_judgments(recorded), P.semantic_judgments(recalculated))
        self.assertIn("parse_signature", recorded["scorer"]["math"])

    def test_identical_lean_snapshots_preserve_exact_full_source_claim(self):
        current, retained = self.lean_sources(additional_root=False)
        result = P.lean_source_compatibility(current, retained, self.root)
        self.assertTrue(result["source_hashes_match"])
        self.assertTrue(result["selector_source_hashes_match"])
        self.assertIsNone(result["reviewed_lakefile_change"])

    def test_reviewed_library_addition_reconstructs_pinned_historical_bytes(self):
        current, retained = self.lean_sources()
        original_current, original_retained = deepcopy(current), deepcopy(retained)
        result = P.lean_source_compatibility(current, retained, self.root)
        self.assertFalse(result["source_hashes_match"])
        self.assertTrue(result["selector_source_hashes_match"])
        self.assertTrue(result["lean_toolchain_hash_matches"])
        self.assertEqual(result["reviewed_lakefile_change"]["module"], "Prlm.ExecutableLearning")
        self.assertEqual(result["reviewed_lakefile_change"]["reconstructed_historical_sha256"],
                         retained["lakefile.lean"])
        self.assertEqual(result["current_lean_source_snapshot_sha256"], current)
        self.assertEqual(result["retained_lean_source_snapshot_sha256"], retained)
        result["retained_lean_source_snapshot_sha256"]["Main.lean"] = "changed returned value"
        self.assertEqual((current, retained), (original_current, original_retained))

    def test_lean_selector_sources_and_toolchain_still_require_exact_hashes(self):
        current, retained = self.lean_sources()
        for name in P.SELECTOR_LEAN_SOURCES | {"lean-toolchain"}:
            changed = {**current, name: "f" * 64}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source/" + name):
                P.lean_source_compatibility(changed, retained, self.root)

    def test_lean_source_inventory_and_digest_types_cannot_be_relaxed(self):
        current, retained = self.lean_sources()
        mutations = [dict(current), {**current, "Prlm/Unexamined.lean": "f" * 64},
                     {**current, "lakefile.lean": "not a hash"}]
        del mutations[0]["Main.lean"]
        for changed in mutations:
            with self.subTest(snapshot=changed), self.assertRaisesRegex(ValueError, "inventory"):
                P.lean_source_compatibility(changed, retained, self.root)
            with self.subTest(retained=changed), self.assertRaisesRegex(ValueError, "inventory"):
                P.lean_source_compatibility(current, changed, self.root)

    def test_other_lake_build_changes_do_not_gain_the_library_exception(self):
        current, retained = self.lean_sources()
        path = self.root / "lakefile.lean"
        original = path.read_bytes()
        mutations = {
            "executable_root": original.replace(b"root := `Main", b"root := `Changed"),
            "package_options": original.replace(b"package prlm", b"package prlm where\n  moreLinkArgs := #[\"-O3\"]"),
            "unreviewed_root": original.replace(b"Prlm.ExecutableLearning", b"Prlm.Other"),
            "another_added_root": original.replace(b"`Prlm.ExecutableLearning", b"`Prlm.Other, `Prlm.ExecutableLearning"),
            "duplicate_addition": original.replace(b"`Prlm.ExecutableLearning", b"`Prlm.ExecutableLearning, `Prlm.ExecutableLearning"),
        }
        for label, data in mutations.items():
            path.write_bytes(data)
            changed = {**current, "lakefile.lean": A.V.sha(data)}
            with self.subTest(change=label), self.assertRaisesRegex(ValueError, "Lake"):
                P.lean_source_compatibility(changed, retained, self.root)
        path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            P.lean_source_compatibility(current, {**retained, "lakefile.lean": "f" * 64}, self.root)

    def test_library_exception_requires_actual_current_replay_source_bytes(self):
        current, retained = self.lean_sources()
        path = self.root / "lakefile.lean"
        path.write_bytes(path.read_bytes() + b"\n-- changed after the replay\n")
        with self.assertRaisesRegex(ValueError, "current Lake bytes"):
            P.lean_source_compatibility(current, retained, self.root)

    def test_catalog_requires_literal_pins_and_unique_run_inventory(self):
        original = self.declaration()
        value, datasets = P.catalog(self.root, "PUBLICATION.json")
        self.assertEqual(value, original)
        self.assertEqual(set(datasets), {"gsm8k", "math"})
        for field, bad in (("source_sha", "main"), ("manifest_sha256", "latest"),
                           ("contract_sha256", "unknown"), ("evidence_path", "../elsewhere")):
            changed = deepcopy(original)
            changed["runs"][0][field] = bad
            write(self.root / "PUBLICATION.json", changed)
            with self.subTest(field=field), self.assertRaises(ValueError):
                P.catalog(self.root, "PUBLICATION.json")
        changed = deepcopy(original)
        changed["runs"].append(deepcopy(changed["runs"][0]))
        write(self.root / "PUBLICATION.json", changed)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            P.catalog(self.root, "PUBLICATION.json")

    def test_dataset_bytes_and_symlinks_are_checked_before_package_replay(self):
        value = self.declaration()
        path = self.root / value["datasets"]["gsm8k"]["path"]
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "dataset bytes"):
            P.catalog(self.root, "PUBLICATION.json")
        path.unlink()
        path.symlink_to(self.root / value["datasets"]["math"]["path"])
        with self.assertRaisesRegex(ValueError, "symlink"):
            P.catalog(self.root, "PUBLICATION.json")

    def test_prior_analysis_cannot_bind_missing_or_extra_sqlite_sidecars(self):
        self.analysis()
        P.analysis_identity(self.root)
        sidecar = self.root / "bundle/original.json-wal"
        sidecar.write_bytes(b"unbound auxiliary data")
        with self.assertRaisesRegex(ValueError, "input inventory"):
            P.analysis_identity(self.root)
        sidecar.unlink()
        manifest = A.read(self.root / "analysis", "MANIFEST.json")
        manifest["provenance"]["inputs"]["missing.sqlite-wal"] = {"bytes": 0, "sha256": A.V.sha(b"")}
        manifest["provenance"]["inputs_sha256"] = A.value_hash(manifest["provenance"]["inputs"])
        write(self.root / "analysis/MANIFEST.json", manifest)
        with self.assertRaisesRegex(ValueError, "input inventory"):
            P.analysis_identity(self.root)

    def test_published_analysis_bytes_and_output_inventory_cannot_drift(self):
        self.analysis()
        manifest = A.read(self.root / "analysis", "MANIFEST.json")
        original = (self.root / "analysis/ANALYSIS.json").read_bytes()
        (self.root / "analysis/ANALYSIS.json").write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "output digest"):
            P.analysis_identity(self.root)
        (self.root / "analysis/ANALYSIS.json").write_bytes(original)
        del manifest["outputs"]["POLICY_EVAL.json"]
        write(self.root / "analysis/MANIFEST.json", manifest)
        with self.assertRaisesRegex(ValueError, "output inventory"):
            P.analysis_identity(self.root)


if __name__ == "__main__":
    unittest.main()
