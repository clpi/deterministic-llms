import unittest
import json
import tempfile
from pathlib import Path
import shutil
from verify_state_portfolio import DIR,audit

class EvidenceTest(unittest.TestCase):
    def test_published_and_tampering(self):
        windows,leaves=audit()
        self.assertGreaterEqual(windows,32)
        self.assertGreater(leaves,windows)
        additional,al=audit(prefix="PROJECTION")
        self.assertGreaterEqual(additional,12);self.assertGreater(al,additional)
        fitted,fl=audit(prefix="ADMITTED")
        self.assertGreaterEqual(fitted,12);self.assertGreater(fl,fitted)
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            for p in DIR.glob("PORTFOLIO_*.json"):shutil.copy(p,dest)
            manifest=json.loads((dest/"PORTFOLIO_MANIFEST.json").read_text())
            target=dest/next(iter(manifest["models"].values()))["file"]
            target.write_bytes(target.read_bytes()+b" ")
            with self.assertRaises(ValueError):audit(dest)
if __name__=="__main__":unittest.main()
