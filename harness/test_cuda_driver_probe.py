import os
from pathlib import Path
import tempfile
import unittest

import cuda_driver_probe as P


class DriverProbeTests(unittest.TestCase):
    def test_compat_and_stub_symlinks_cannot_be_selected_as_host(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            real = root / "compat" / "libcuda.so.1"
            real.parent.mkdir()
            real.write_bytes(b"diagnostic fixture")
            link = root / "host" / "libcuda.so.1"
            link.parent.mkdir()
            link.symlink_to(real)
            self.assertFalse(P.is_host_driver_path(real))
            self.assertFalse(P.is_host_driver_path(link))
            self.assertNotIn(str(link.parent), P.candidate_directories(extra=[str(link.parent)]))

    def test_noncompat_driver_directory_wins_without_mutating_environment(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "libcuda.so.1").write_bytes(b"driver fixture")
            dirs = P.candidate_directories(extra=[d, d])
            self.assertEqual(dirs.count(str(Path(d).resolve())), 1)
            old = {"LD_LIBRARY_PATH": "/cuda/compat::/runtime/lib", "UNCHANGED": "1"}
            result = P.host_first_environment(old, dirs)
            self.assertTrue(result["LD_LIBRARY_PATH"].startswith(str(Path(d).resolve()) + ":"))
            self.assertEqual(result["UNCHANGED"], "1")
            self.assertEqual(old["LD_LIBRARY_PATH"], "/cuda/compat::/runtime/lib")

    def test_no_candidate_does_not_invent_fix(self):
        with self.assertRaises(ValueError):
            P.host_first_environment({}, [])

    def test_probe_is_a_fresh_interpreter_and_preserves_failure(self):
        r = P.probe('import json, os; print("PRLM_CUDA_PROBE " + json.dumps({"pid":os.getpid(), "cuda_initialized":False}))', dict(os.environ), 5)
        self.assertEqual(r["returncode"], 0)
        self.assertNotEqual(r["result"]["pid"], os.getpid())
        self.assertFalse(r["result"]["cuda_initialized"])


if __name__ == "__main__":
    unittest.main()
