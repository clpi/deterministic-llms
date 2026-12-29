"""Offline consistency checks on the published measurements."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from report_deep import ROOT, report


class EvidenceTests(unittest.TestCase):
    def test_report(self):
        directory = ROOT/"out/deep"
        self.assertEqual(report(directory),(directory/"RESULTS.md").read_text())
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp)/"deep"
            shutil.copytree(directory,copy)
            for name, change in [
                ("gpt2-reference",lambda r:r["rows"][0]["tokens"].pop()),
                ("gpt2-response",lambda r:r["rows"][0]["methods"]["response_only"].update(nll_sum=0)),
                ("gpt2-deep",lambda r:r["rows"][1]["replay"].update(checked=8)),
                ("gpt2-steering",lambda r:r["optimal"].update(cost=0))
            ]:
                path = copy/(name+".json")
                obj = json.loads(path.read_text())
                change(obj)
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    report(copy)
                shutil.copy(directory/path.name,path)


if __name__ == "__main__":
    unittest.main()
