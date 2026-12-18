"""Multipart evidence, raw-size boundary and independent archive attack controls."""
from copy import deepcopy
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest

import idol_evidence as E


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_manifest(package, value):
    value["manifest_sha256"] = E.manifest_id(value)
    (package / E.MANIFEST).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def reframe(package, data, manifest):
    """Forge transport-consistent bytes so archive checks, not hashes, must fail."""
    for path in package.glob("*.part*"):
        path.unlink()
    manifest = deepcopy(manifest)
    manifest["archive"].update(bytes=len(data), sha256=sha(data))
    manifest["parts"] = []
    for index, start in enumerate(range(0, len(data), E.PART_BYTES)):
        part = data[start:start + E.PART_BYTES]
        name = E.part_name(index)
        (package / name).write_bytes(part)
        manifest["parts"].append({"name": name, "index": index, "offset": start,
                                  "bytes": len(part), "sha256": sha(part)})
    save_manifest(package, manifest)


def tar_bytes(entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data, kind in entries:
            info = E.header(name, len(data))
            info.type = kind
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = "../../escaped"
                info.size = 0
            archive.addfile(info, io.BytesIO(data) if info.size else None)
    return output.getvalue()


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="prlm-evidence-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        (self.bundle / "record.json").write_bytes(b'{"result":"retained"}\n')

    def packed(self):
        package = self.root / "parts"
        return package, E.pack(self.bundle, package)

    def test_multipart_roundtrip_preserves_every_byte_and_optional_independent_roots(self):
        (self.bundle / "large.bin").write_bytes(os.urandom(2 * E.PART_BYTES + 12345))
        (self.bundle / "nested").mkdir()
        (self.bundle / "nested/item").write_bytes(b"nested")
        (self.bundle / "nested-before").write_bytes(b"sort paths by portable string")
        analysis, replay = self.root / "analysis", self.root / "replay"
        analysis.mkdir(); replay.mkdir()
        (analysis / "ANALYSIS.json").write_text('{"qualified":true}')
        (replay / "REPLAY.json").write_text('{"replayed":true}')
        package = self.root / "parts"
        manifest = E.pack(self.bundle, package, analysis=analysis, replay=replay)
        self.assertGreaterEqual(len(manifest["parts"]), 3)
        self.assertTrue(all(0 < row["bytes"] <= 1024 * 1024 for row in manifest["parts"]))
        self.assertEqual(manifest["roots"], ["analysis", "bundle", "replay"])
        restored = self.root / "restored"
        E.unpack(package, restored, manifest_sha256=sha((package / E.MANIFEST).read_bytes()))
        expected = {name: record for name, record in manifest["files"].items()}
        observed = {}
        for path in restored.rglob("*"):
            if path.is_file():
                with path.open("rb") as stream:
                    observed[path.relative_to(restored).as_posix()] = E.hashed(stream)
        self.assertEqual(observed, expected)
        self.assertEqual((restored / "bundle/large.bin").read_bytes(), (self.bundle / "large.bin").read_bytes())
        self.assertNotIn(str(self.root), (package / E.MANIFEST).read_text())

    def test_deterministic_archive_ignores_host_paths_modes_and_timestamps(self):
        first, original = self.packed()
        os.chmod(self.bundle / "record.json", 0o755)
        os.utime(self.bundle / "record.json", (12345, 12345))
        second = self.root / "second"
        repeated = E.pack(self.bundle, second)
        self.assertEqual(original, repeated)
        for path in first.iterdir():
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())

    def test_cli_reports_the_literal_manifest_pin_for_unpack(self):
        package, output = self.root / "parts", io.StringIO()
        with redirect_stdout(output):
            E.main(["pack", str(self.bundle), str(package)])
        receipt = json.loads(output.getvalue())
        self.assertEqual(receipt["manifest_file_sha256"], sha((package / E.MANIFEST).read_bytes()))
        with redirect_stdout(io.StringIO()):
            E.main(["unpack", str(package), str(self.root / "restored"),
                    "--manifest-sha256", receipt["manifest_file_sha256"]])
        self.assertEqual((self.root / "restored/bundle/record.json").read_bytes(),
                         (self.bundle / "record.json").read_bytes())

    def test_raw_file_above_old_256_mib_limit_streams(self):
        # Sparse source avoids a large fixture allocation. Extraction streams
        # the actual 257 MiB; neither helper can load it as one bytes object.
        size = 257 * 1024 * 1024 + 17
        path = self.bundle / "large.sqlite"
        with path.open("wb") as stream:
            stream.truncate(size)
        package, manifest = self.packed()
        self.assertGreater(manifest["raw_bytes"], 256 * 1024 * 1024)
        restored = self.root / "restored"
        E.unpack(package, restored)
        self.assertEqual((restored / "bundle/large.sqlite").stat().st_size, size)
        with (restored / "bundle/large.sqlite").open("rb") as stream:
            self.assertEqual(E.hashed(stream), manifest["files"]["bundle/large.sqlite"])

    def test_changed_missing_reordered_and_extra_parts_are_rejected(self):
        (self.bundle / "random.bin").write_bytes(os.urandom(E.PART_BYTES + 100))
        package, original = self.packed()
        for fault in ("changed", "missing", "reordered", "extra"):
            case = self.root / fault
            shutil.copytree(package, case)
            if fault == "changed":
                path = case / E.part_name(0)
                with path.open("r+b") as stream:
                    stream.seek(50)
                    stream.write(b"changed!")
            elif fault == "missing":
                (case / E.part_name(0)).unlink()
            elif fault == "reordered":
                altered = deepcopy(original)
                altered["parts"].reverse()
                save_manifest(case, altered)
            else:
                (case / "unexpected.part9999").write_bytes(b"unexpected")
            destination = self.root / (fault + "-restored")
            with self.subTest(fault=fault), self.assertRaises((ValueError, OSError)):
                E.unpack(case, destination)
            self.assertFalse(destination.exists())

    def test_manifest_external_pin_and_internal_digest_are_checked(self):
        package, manifest = self.packed()
        with self.assertRaisesRegex(ValueError, "external manifest"):
            E.unpack(package, self.root / "wrong", manifest_sha256="0" * 64)
        manifest["raw_bytes"] += 1
        (package / E.MANIFEST).write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest identity"):
            E.unpack(package, self.root / "changed")

    def test_raw_data_hash_is_checked_even_with_valid_recomputed_transport_hashes(self):
        package, manifest = self.packed()
        old = (self.bundle / "record.json").read_bytes()
        forged = tar_bytes([("bundle/record.json", b"x" * len(old), tarfile.REGTYPE)])
        reframe(package, gzip.compress(forged, mtime=0), manifest)
        with self.assertRaisesRegex(ValueError, "raw evidence file identity"):
            E.unpack(package, self.root / "changed")
        self.assertFalse((self.root / "changed").exists())

    def test_missing_duplicate_unexpected_archive_files_are_rejected(self):
        package, manifest = self.packed()
        entry = ("bundle/record.json", (self.bundle / "record.json").read_bytes(), tarfile.REGTYPE)
        cases = {"missing": [], "duplicate": [entry, entry],
                 "unexpected": [entry, ("bundle/unexpected", b"x", tarfile.REGTYPE)]}
        for name, entries in cases.items():
            case = self.root / name
            shutil.copytree(package, case)
            reframe(case, gzip.compress(tar_bytes(entries), mtime=0), manifest)
            with self.subTest(name=name), self.assertRaises(ValueError):
                E.unpack(case, self.root / (name + "-restored"))
            self.assertFalse((self.root / (name + "-restored")).exists())

    def test_traversal_and_absolute_archive_names_do_not_escape_destination(self):
        package, manifest = self.packed()
        for index, name in enumerate(("../escaped", "/escaped", "bundle/../escaped", "bundle\\escaped")):
            case = self.root / ("unsafe" + str(index))
            shutil.copytree(package, case)
            output = io.BytesIO()
            with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                member = tarfile.TarInfo(name)
                member.size, member.mode = 1, 0o644
                archive.addfile(member, io.BytesIO(b"x"))
            reframe(case, gzip.compress(output.getvalue(), mtime=0), manifest)
            with self.subTest(name=name), self.assertRaises(ValueError):
                E.unpack(case, self.root / ("unsafe-restored" + str(index)))
        self.assertFalse((self.root / "escaped").exists())

    def test_links_directories_and_extended_headers_are_refused_before_processing(self):
        package, manifest = self.packed()
        for index, kind in enumerate((tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE,
                                      tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME)):
            case = self.root / ("type" + str(index))
            shutil.copytree(package, case)
            data = tar_bytes([("bundle/record.json", b"x", kind)])
            reframe(case, gzip.compress(data, mtime=0), manifest)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "regular USTAR"):
                E.unpack(case, self.root / ("type-restored" + str(index)))

    def test_data_after_tar_terminator_is_not_silently_ignored(self):
        package, manifest = self.packed()
        entry = ("bundle/record.json", (self.bundle / "record.json").read_bytes(), tarfile.REGTYPE)
        data = tar_bytes([entry]) + tar_bytes([("bundle/hidden", b"x", tarfile.REGTYPE)])
        reframe(package, gzip.compress(data, mtime=0), manifest)
        with self.assertRaisesRegex(ValueError, "trailing archive"):
            E.unpack(package, self.root / "trailing")

    def test_input_symlinks_and_existing_or_nested_destinations_are_refused(self):
        (self.bundle / "linked").symlink_to(self.bundle / "record.json")
        with self.assertRaisesRegex(ValueError, "symlink"):
            E.pack(self.bundle, self.root / "linked-parts")
        (self.bundle / "linked").unlink()
        package, _ = self.packed()
        with self.assertRaisesRegex(ValueError, "fresh package"):
            E.pack(self.bundle, package)
        with self.assertRaisesRegex(ValueError, "fresh package"):
            E.pack(self.bundle, self.bundle / "parts")
        with self.assertRaisesRegex(ValueError, "fresh reconstruction"):
            E.unpack(package, self.bundle)
        with self.assertRaisesRegex(ValueError, "fresh reconstruction"):
            E.unpack(package, package / "restored")


if __name__ == "__main__":
    unittest.main()
