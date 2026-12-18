"""No GPU or provider calls: adapter pins and truthful completion boundaries."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest

import hf_executable_run as X
import hf_idol_run as L


class RelationalLauncherTests(unittest.TestCase):
    def test_source_adapter_uses_exact_contract_and_verifies_own_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            data = {name: (name + "\n").encode() for name in X.REQUIRED}
            data[X.SELF] = Path(X.__file__).read_bytes()
            data[X.CONTRACT] = b'{"fixture":true}\n'
            tree = {"sha": "a" * 40, "tree": [{"path": name, "mode": "100644", "type": "blob",
                "size": len(value), "sha": hashlib.sha1(b"blob " + str(len(value)).encode() + b"\0" + value).hexdigest()}
                for name, value in data.items()]}
            def fetch(url, limit, deadline):
                return json.dumps(tree).encode() if "api.github.com" in url else data[url.split("/" + "b" * 40 + "/")[1]]
            receipt = X.checkout("b" * 40, Path(directory) / "source", L.sha(data[X.CONTRACT]),
                time.monotonic() + 10, download=fetch)
            self.assertIn(X.WORKER, receipt["files"])
            self.assertNotIn(L.CONTRACT, receipt["files"])
            with self.assertRaisesRegex(ValueError, "contract differs"):
                X.checkout("b" * 40, Path(directory) / "other", "0" * 64,
                    time.monotonic() + 10, download=fetch)

    def test_worker_reserves_finalization_and_maps_transport_phase(self):
        args = argparse.Namespace(phase="main", source_sha="a" * 40)
        command = X.worker_command(Path("/src"), Path("/out"), 200, args)
        self.assertEqual(command[command.index("--seconds") + 1], "80")
        self.assertEqual(command[command.index("--phase") + 1], "eval")
        self.assertEqual(command[command.index("--source-commit") + 1], "a" * 40)
        with self.assertRaises(L.DeadlineExceeded):
            X.worker_command(Path("/src"), Path("/out"), 30, args)

    def test_deadlined_or_relabelled_output_is_never_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            experiment = output / "experiment"
            experiment.mkdir()
            results = experiment / "RESULTS.json"
            results.write_text('{"fixture":true}')
            run = {"schema": "prlm.executable-relations-hf.v1", "status": "completed", "phase": "dev",
                "contract_sha256": "a" * 64, "cases": [str(i) for i in range(6)], "states_per_case": [1] * 6,
                "methods": ["retained_repair"], "results_sha256": L.sha(results.read_bytes())}
            path = experiment / "RUN.json"
            path.write_text(json.dumps(run))
            self.assertEqual(X.worker_completion(output, "a" * 64, "smoke")["contracts"], 6)
            for key, value in (("status", "incomplete"), ("phase", "eval"), ("results_sha256", "b" * 64)):
                altered = dict(run, **{key: value})
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    X.worker_completion(output, "a" * 64, "smoke")


if __name__ == "__main__":
    unittest.main()
