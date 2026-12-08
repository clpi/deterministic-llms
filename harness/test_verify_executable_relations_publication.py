"""Archive corruption and immutable-source controls, with no model invocation.

The tiny Git repositories below contain explicit test modules. They test which
bytes an isolated replay interpreter executes, not model quality or accuracy.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import verify_executable_relations_publication as V


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def write_zip(path, entries):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, data in entries:
                archive.writestr(name, data)


class ArchiveControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="publication-archive-control-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def package(self, entries=None):
        archive, package = self.root / "input.zip", self.root / "package"
        write_zip(archive, entries or [("experiment/RESULTS.json", b'{"actual":false}\n'),
                                     ("launcher/SOURCE.json", b'{"fixture":true}\n')])
        result = V.pack(package, archive=archive)
        return package, result

    def change_manifest(self, package, change):
        path = package / "MANIFEST.json"
        value = json.loads(path.read_bytes())
        change(value)
        path.write_bytes(encoded(value))
        return V.sha(path.read_bytes())

    def test_exact_existing_zip_roundtrip_splits_at_four_mebibytes(self):
        data = bytes(range(256)) * ((V.PART_BYTES // 256) + 1)
        package, result = self.package([("retained/raw.bin", data)])
        self.assertEqual(result["parts"], 2)
        manifest = json.loads((package / "MANIFEST.json").read_bytes())
        joined = b"".join((package / part["name"]).read_bytes() for part in manifest["parts"])
        self.assertEqual(joined, (self.root / "input.zip").read_bytes())
        self.assertTrue(all(part["bytes"] <= 4 << 20 for part in manifest["parts"]))
        restored = self.root / "restored"
        V.unpack(package, restored, result["manifest_sha256"])
        self.assertEqual((restored / "retained/raw.bin").read_bytes(), data)

    def test_directory_packaging_is_reproducible(self):
        source = self.root / "source"
        (source / "nested").mkdir(parents=True)
        (source / "nested/data.json").write_text('{"same":true}\n')
        first = V.pack(self.root / "first", directory=source)
        os.utime(source / "nested/data.json", (1000000000, 1000000000))
        second = V.pack(self.root / "second", directory=source)
        self.assertEqual(first, second)
        self.assertEqual((self.root / "first/MANIFEST.json").read_bytes(),
                         (self.root / "second/MANIFEST.json").read_bytes())

    def test_outer_manifest_pin_cannot_be_rewritten_with_artifact(self):
        package, result = self.package()
        self.change_manifest(package, lambda value: value.update(raw_bytes=0))
        with self.assertRaisesRegex(ValueError, "external archive manifest digest"):
            V.unpack(package, self.root / "restored", result["manifest_sha256"])

    def test_corrupted_part_fails_before_any_extracted_destination(self):
        package, result = self.package()
        part = package / "evidence.zip.part0000"
        data = bytearray(part.read_bytes()); data[len(data) // 2] ^= 1
        part.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "part digest"):
            V.unpack(package, self.root / "restored", result["manifest_sha256"])
        self.assertFalse((self.root / "restored").exists())

    def test_missing_and_extra_parts_cannot_be_silently_ignored(self):
        package, result = self.package()
        (package / "extra.zip.part").write_bytes(b"unreviewed")
        with self.assertRaisesRegex(ValueError, "unlisted or missing"):
            V.unpack(package, self.root / "restored", result["manifest_sha256"])
        (package / "extra.zip.part").unlink()
        (package / "evidence.zip.part0000").unlink()
        with self.assertRaises(OSError):
            V.unpack(package, self.root / "restored", result["manifest_sha256"])

    def test_rehashed_manifest_cannot_hide_extra_zip_members(self):
        package, _ = self.package()
        def drop(value):
            deleted = value["files"].pop("launcher/SOURCE.json")
            value["raw_bytes"] -= deleted["bytes"]
        pin = self.change_manifest(package, drop)
        with self.assertRaisesRegex(ValueError, "ZIP file inventory"):
            V.unpack(package, self.root / "restored", pin)
        self.assertFalse((self.root / "restored").exists())

    def test_rehashed_manifest_cannot_falsify_extracted_content_hash(self):
        package, _ = self.package()
        def alter(value):
            value["files"]["experiment/RESULTS.json"]["sha256"] = "0" * 64
        pin = self.change_manifest(package, alter)
        with self.assertRaisesRegex(ValueError, "extracted file digest"):
            V.unpack(package, self.root / "restored", pin)

    def test_unsafe_paths_duplicates_aliases_and_collisions_fail_before_writing(self):
        cases = [
            [("safe", b"a"), ("../escape", b"b")],
            [("/absolute", b"a")], [("a\\b", b"a")], [("C:/drive", b"a")],
            [("a/./b", b"a")], [("a//b", b"a")], [("a/../b", b"a")],
            [("same", b"a"), ("same", b"b")],
            [("Case", b"a"), ("case", b"b")],
            [("a", b"a"), ("a/b", b"b")],
            [("A", b"a"), ("a/b", b"b")],
        ]
        for index, entries in enumerate(cases):
            with self.subTest(paths=[name for name, _ in entries]):
                archive, stage = self.root / (str(index) + ".zip"), self.root / ("stage" + str(index))
                write_zip(archive, entries); stage.mkdir()
                with self.assertRaises(ValueError):
                    V.zip_inventory(archive, extract=stage)
                self.assertEqual(list(stage.iterdir()), [])

    def test_links_special_files_and_directory_entries_are_refused(self):
        for kind in (stat.S_IFLNK, stat.S_IFCHR, stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFDIR):
            with self.subTest(kind=kind):
                info = zipfile.ZipInfo("entry")
                info.create_system = 3
                info.external_attr = (kind | 0o644) << 16
                archive = self.root / (str(kind) + ".zip")
                write_zip(archive, [(info, b"target")])
                with self.assertRaisesRegex(ValueError, "links, special files"):
                    V.zip_inventory(archive)

    def test_zip_member_and_total_expansion_caps_apply_to_actual_archive(self):
        archive = self.root / "larger.zip"
        write_zip(archive, [("a", b"x" * 80), ("b", b"y" * 80)])
        with patch.object(V, "MAX_FILE", 64), self.assertRaisesRegex(ValueError, "member exceeds"):
            V.zip_inventory(archive)
        with patch.object(V, "MAX_RAW", 120), self.assertRaisesRegex(ValueError, "total bound"):
            V.zip_inventory(archive)

    def test_trailing_prepended_and_overlarge_directory_are_refused(self):
        archive = self.root / "base.zip"
        write_zip(archive, [("a", b"data")])
        raw = archive.read_bytes()
        for label, changed in (("trailing", raw + b"ignored"), ("preamble", b"executable" + raw)):
            with self.subTest(label=label):
                path = self.root / (label + ".zip"); path.write_bytes(changed)
                with self.assertRaises(ValueError):
                    V.zip_inventory(path)
        with patch.object(V, "MAX_DIRECTORY", 1), self.assertRaisesRegex(ValueError, "oversized ZIP"):
            V.zip_inventory(archive)

    def test_source_or_part_symlink_is_never_followed(self):
        package, result = self.package()
        part = package / "evidence.zip.part0000"
        original = self.root / "outside.zip"; part.rename(original); part.symlink_to(original)
        with self.assertRaises(OSError):
            V.unpack(package, self.root / "restored", result["manifest_sha256"])
        source = self.root / "source"; source.mkdir()
        (source / "link").symlink_to(original)
        with self.assertRaisesRegex(ValueError, "source symlink"):
            V.pack(self.root / "new-package", directory=source)

    def test_partial_capture_cannot_take_complete_replay_path(self):
        (self.root / "partial-evidence").mkdir()
        with self.assertRaises(OSError):
            V.replay_complete(self.root, {"source_sha": V.PRODUCER, "contract_sha256": "0" * 64})


class SourceIsolationControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="publication-source-control-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.repository = self.root / "repository"; self.repository.mkdir()
        self.harness = self.repository / "harness"; self.harness.mkdir()
        (self.repository / "tasks").mkdir()
        (self.harness / "executable_work.py").write_text('VALUE = "immutable-test-producer"\n')
        (self.harness / "incremental_runtime.py").write_text('import executable_work\nVALUE = executable_work.VALUE\n')
        self.contract = b'{"scope":"explicit-source-isolation-fixture"}\n'
        (self.repository / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json").write_bytes(self.contract)
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=self.repository, stderr=subprocess.DEVNULL).decode().strip()
        git("init", "-q")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "add", ".")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "immutable test producer")
        self.commit = git("rev-parse", "HEAD")
        self.mapping = V.restore_producer(self.repository, self.commit, self.root / "restored-source")
        self.evidence = self.root / "evidence"
        (self.evidence / "launcher").mkdir(parents=True)
        (self.evidence / "experiment").mkdir()
        (self.evidence / "experiment/CONTRACT.json").write_bytes(self.contract)
        self.launcher = {"source_sha": self.commit, "git_tree": self.mapping["resolved_root_tree"],
                         "contract_sha256": V.sha(self.contract), "files": self.mapping["files"]}
        (self.evidence / "launcher/SOURCE.json").write_bytes(encoded(self.launcher))
        self.declaration = {"source_sha": self.commit, "contract_sha256": V.sha(self.contract), "phase": "dev"}
        # The independent verifier is current trusted test code, intentionally
        # absent from the earlier producer commit. Only its imported semantics
        # must come from that commit, just like the real verifier's architecture.
        (self.harness / "verify_executable_relations.py").write_text('''import hashlib,pathlib
import executable_work,incremental_runtime
def verify(root, *, contract, source_root):
    assert executable_work.VALUE == incremental_runtime.VALUE == "immutable-test-producer"
    return {"verified": True, "phase": "dev", "contract_sha256": hashlib.sha256(pathlib.Path(contract).read_bytes()).hexdigest(),
            "source": {"executed_replay_sources": {"harness/" + name + ".py": {"executed_path": module.__file__}
                       for name,module in (("executable_work",executable_work),("incremental_runtime",incremental_runtime))}},
            "inference": {"physical_model_calls": 1}, "fixture_value": executable_work.VALUE}
''')

    def replay(self):
        with patch.object(V, "PRODUCER", self.commit):
            return V.replay_complete(self.evidence, self.declaration, repository=self.repository, timeout=10)

    def test_cwd_pythonpath_and_newer_harness_cannot_shadow_pinned_modules(self):
        attacker = self.root / "attacker"; attacker.mkdir()
        payload = 'raise RuntimeError("UNPINNED MODULE EXECUTED")\n'
        for module in ("executable_work.py", "incremental_runtime.py"):
            (self.repository / module).write_text(payload)
            (self.harness / module).write_text(payload)
            (attacker / module).write_text(payload)
        with patch.dict(os.environ, {"PYTHONPATH": str(attacker) + os.pathsep + str(self.harness)}):
            result = self.replay()
        self.assertTrue(result["isolated_producer_imports"])
        self.assertEqual(result["verification"]["fixture_value"], "immutable-test-producer")
        self.assertEqual(result["producer_source_sha"], self.commit)

    def test_source_tamper_is_rejected_even_with_unchanged_pinned_git_commit(self):
        source = self.root / "restored-source"
        (source / "harness/executable_work.py").write_text("VALUE = 'changed'\n")
        with self.assertRaisesRegex(ValueError, "restored executable source was changed"):
            V.validate_producer_files(source, self.mapping)

    def test_git_replacement_ref_cannot_redefine_the_literal_source_commit(self):
        (self.harness / "executable_work.py").write_text("VALUE = 'replacement'\n")
        subprocess.check_call(["git", "add", "harness/executable_work.py"], cwd=self.repository)
        subprocess.check_call(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                               "commit", "-qm", "different test producer"], cwd=self.repository)
        changed = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repository).decode().strip()
        subprocess.check_call(["git", "replace", self.commit, changed], cwd=self.repository)
        destination = self.root / "replacement-resistant-source"
        mapping = V.restore_producer(self.repository, self.commit, destination)
        self.assertEqual(mapping, self.mapping)
        self.assertIn("immutable-test-producer", (destination / "harness/executable_work.py").read_text())

    def test_independent_verifier_must_not_change_while_its_identity_is_recorded(self):
        verifier = self.harness / "verify_executable_relations.py"
        text = verifier.read_text().replace('    assert executable_work.VALUE',
            '    pathlib.Path(__file__).write_text("changed during replay")\n    assert executable_work.VALUE')
        verifier.write_text(text)
        with self.assertRaisesRegex(ValueError, "independent verifier source changed"):
            self.replay()

    def test_source_manifest_cannot_name_another_blob_or_remove_dependency(self):
        altered = deepcopy(self.launcher)
        altered["files"]["harness/executable_work.py"]["git_blob"] = "0" * 40
        (self.evidence / "launcher/SOURCE.json").write_bytes(encoded(altered))
        with self.assertRaisesRegex(ValueError, "source path/blob"):
            self.replay()
        altered = deepcopy(self.launcher)
        del altered["files"]["harness/incremental_runtime.py"]
        (self.evidence / "launcher/SOURCE.json").write_bytes(encoded(altered))
        with self.assertRaisesRegex(ValueError, "source inventory"):
            self.replay()

    def test_exact_commit_treeish_works_but_unrelated_tree_is_rejected(self):
        self.launcher["git_tree"] = self.commit
        (self.evidence / "launcher/SOURCE.json").write_bytes(encoded(self.launcher))
        self.assertTrue(self.replay()["full_replay"])
        self.launcher["git_tree"] = "0" * 40
        (self.evidence / "launcher/SOURCE.json").write_bytes(encoded(self.launcher))
        with self.assertRaisesRegex(ValueError, "treeish"):
            self.replay()

    def test_child_must_report_actual_modules_inside_the_restored_tree(self):
        verifier = self.harness / "verify_executable_relations.py"
        text = verifier.read_text().replace('"executed_path": module.__file__',
                                             '"executed_path": str(pathlib.Path(__file__).parent / (name + ".py"))')
        verifier.write_text(text)
        with self.assertRaisesRegex(ValueError, "outside the restored producer closure"):
            self.replay()


class CatalogControls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="publication-catalog-control-")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.entry = {"id": "test-dev", "kind": "complete", "phase": "dev", "source_sha": V.PRODUCER,
                      "contract_sha256": "1" * 64, "manifest_sha256": "2" * 64, "evidence_path": "evidence"}

    def catalog(self, entries):
        (self.root / "PUBLICATION.json").write_bytes(encoded({"schema": V.CATALOG_SCHEMA, "runs": entries}))
        return V.catalog(self.root, "PUBLICATION.json")

    def test_no_empty_or_partial_only_publication_success(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.catalog([])
        negative = {**self.entry, "kind": "partial-negative", "source_sha": V.PARTIAL_PRODUCER}
        with self.assertRaisesRegex(ValueError, "partial-only"):
            self.catalog([negative])

    def test_catalog_cannot_choose_source_verifier_or_external_path(self):
        for field, value in (("source_sha", "3" * 40), ("evidence_path", "../elsewhere"),
                             ("verifier", "attacker.py")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.catalog([{**self.entry, field: value}])

    def test_all_load_failures_are_not_reported_as_verified_model_evidence(self):
        self.catalog([self.entry])
        replay = {"full_replay": True, "complete_export": True, "verification": {"inference": {"physical_model_calls": 0}}}
        with patch.object(V, "unpack", return_value={"archive": {"sha256": "4" * 64}}), \
             patch.object(V, "replay_complete", return_value=replay), \
             self.assertRaisesRegex(ValueError, "no complete artifact with actual model observations"):
            V.verify(repository=self.root, catalog_path="PUBLICATION.json")

    def test_duplicate_complete_phase_is_not_a_second_independent_run(self):
        with self.assertRaisesRegex(ValueError, "duplicate complete phase"):
            self.catalog([self.entry, {**self.entry, "id": "renamed-same-dev"}])


if __name__ == "__main__":
    unittest.main()
