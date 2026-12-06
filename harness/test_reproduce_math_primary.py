"""Offline tamper controls for the retained real MATH-500 evidence bundle."""
import copy
import gzip
import json
from pathlib import Path
import tempfile

import reproduce_math_primary as R


def rejected(manifest, compressed, expected):
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        (directory / "manifest.json").write_text(json.dumps(manifest))
        (directory / manifest["raw"]["file"]).write_bytes(compressed)
        try:
            R.verify_bundle(directory)
        except ValueError as error:
            assert expected in str(error), str(error)
        else:
            raise AssertionError("tampered evidence was accepted")


def main():
    manifest, payload = R.verify_bundle()
    packed = (R.BUNDLE / manifest["raw"]["file"]).read_bytes()
    rejected(manifest, bytes([packed[0] ^ 1]) + packed[1:], "compressed capture hash mismatch")
    for mutation, expected in (("duplicate", "duplicated problem identity"),
                               ("answer", "original shard hash mismatch")):
        lines = payload.splitlines(keepends=True)
        row = json.loads(lines[0])
        if mutation == "duplicate":
            row["index"] = 1
        else:
            row["gold"] = "tampered answer"
        lines[0] = (json.dumps(row) + "\n").encode()
        altered = b"".join(lines)
        compressed = gzip.compress(altered, mtime=0)
        metadata = copy.deepcopy(manifest)
        # Give the attacker the outer content hashes. The independent original
        # shard identities and exact problem population must still reject it.
        metadata["raw"]["gzip_sha256"] = R.digest(compressed)
        metadata["raw"]["jsonl_sha256"] = R.digest(altered)
        rejected(metadata, compressed, expected)
    print("ok: real 500-row capture verified; corrupted gzip, duplicate ID, and altered answer rejected")


if __name__ == "__main__":
    main()
