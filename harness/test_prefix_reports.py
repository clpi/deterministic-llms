"""Audit the packaged model bindings, reports and negative controls offline."""
import hashlib
import json
import unittest

from safetensors import safe_open

import report_context
from report_prefix import NAMES, OUT, render, validate


class Reports(unittest.TestCase):
    def test_tables(self):
        self.assertEqual((OUT/"PACKAGES.md").read_text(), render())
        self.assertEqual((OUT/"CONTEXT.md").read_text(), report_context.render())

    def test_binding(self):
        sums = {k:v for v,k in (s.split() for s in (OUT/"SHA256SUMS").read_text().splitlines())}
        pins = json.loads((OUT.parent/"pretrained-adaptation/PORTFOLIO_MANIFEST.json").read_text())
        for name in NAMES:
            path = OUT/f"{name}.safetensors"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sums[path.name])
            short = json.loads((OUT/f"{name}-prefix.json").read_text())
            long = json.loads((OUT/f"{name}-context.json").read_text())
            with safe_open(path, framework="pt") as f:
                self.assertEqual(f.metadata(), short["binding"])
                self.assertEqual(f.metadata(), long["binding"])
            ident = pins["development"][short["model"]]["identity"]
            self.assertEqual(short["binding"]["checkpoint"], ident["weight_sha256"])
            for record in (short, long):
                for key, width in (("surface", 10), ("deep", 19)):
                    self.assertEqual(len(record["params"][key]), width)
            self.assertEqual(len(long["params"]["feedback"]), 30)

    def test_refuse(self):
        manifest = (OUT/"packages.json").read_bytes()
        row = json.loads((OUT/"gpt2-prefix.json").read_text())
        validate(row, manifest)
        row["changes"]["protected"][0] = 1
        with self.assertRaisesRegex(ValueError, "decision"):
            validate(row, manifest)
        row["changes"]["protected"][0] = 0
        row["results"]["mixture"]["nll"][0] += 10
        with self.assertRaisesRegex(ValueError, "regret"):
            validate(row, manifest)


if __name__ == "__main__":
    unittest.main()
