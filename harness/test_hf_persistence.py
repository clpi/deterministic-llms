"""No network, billing, GPU, or credentials are used by these persistence checks."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hf_persistence as P


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mount = patch.object(P.os.path, "ismount", return_value=True)
        self.mount.start()
        self.addCleanup(self.mount.stop)
        self.environment = patch.dict(os.environ, {"HF_HOME": str(self.root / "empty-cache")}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_separate_invocation_reads_exact_persisted_bytes(self):
        first = P.probe("write", self.root, "test-nonce")
        second = P.probe("verify", self.root, "test-nonce")
        self.assertEqual(first["payload_sha256"], second["payload_sha256"])
        self.assertTrue(second["verified"])
        self.assertFalse(second["remote_retention_guaranteed"])
        self.assertFalse(list(self.root.rglob("*.tmp")))
        with self.assertRaisesRegex(ValueError, "already exists"):
            P.probe("write", self.root, "test-nonce")

    def test_missing_or_changed_remote_payload_cannot_pass(self):
        with self.assertRaises(FileNotFoundError):
            P.probe("verify", self.root, "test-nonce")
        P.probe("write", self.root, "test-nonce")
        (self.root / "_persistence_probes/test-nonce/payload.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "payload mismatch"):
            P.probe("verify", self.root, "test-nonce")

    def test_mount_and_token_guards_precede_writing(self):
        with patch.object(P.os.path, "ismount", return_value=False):
            with self.assertRaisesRegex(ValueError, "mount root"):
                P.probe("write", self.root, "test-nonce")
        with patch.dict(os.environ, {"HF_TOKEN": "not-a-real-token"}):
            with self.assertRaisesRegex(ValueError, "token"):
                P.probe("write", self.root, "test-nonce")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_credential_file_and_path_traversal_refused(self):
        token = self.root / "credential"
        token.write_text("not-a-real-token")
        with patch.dict(os.environ, {"HF_TOKEN_PATH": str(token)}):
            with self.assertRaisesRegex(ValueError, "credential file"):
                P.probe("write", self.root, "test-nonce")
        with self.assertRaisesRegex(ValueError, "nonce"):
            P.probe("write", self.root, "../../escape")


if __name__ == "__main__":
    unittest.main()
