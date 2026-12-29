import json,statistics,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
class FactorizationEvidence(unittest.TestCase):
    def test_published(self):
        d=json.loads((ROOT/"out/pretrained-adaptation/PORTFOLIO_FACTORIZATION.json").read_text())
        self.assertEqual(d["schema"],"prlm.portfolio.factorization.v1")
        self.assertEqual(len(d["models"]),4)
        manifest=json.loads((ROOT/"out/pretrained-adaptation/PORTFOLIO_MANIFEST.json").read_text())
        for key,rec in d["models"].items():
            self.assertEqual(rec["weight_sha256"],manifest["development"][key]["identity"]["weight_sha256"])
            self.assertEqual([r["tokens"] for r in rec["rows"]],[32,64,128])
            for r in rec["rows"]:
                self.assertLessEqual(r["max_abs_error"],1e-12)
                self.assertEqual(r["leaf_matrix_bytes"],r["leaves"]*r["vocabulary"]*8)
                self.assertEqual(r["factor_bytes"],(r["neural_factors"]+r["memory_factors"])*r["vocabulary"]*8)
                self.assertEqual(len(r["explicit_seconds"]),5);self.assertEqual(len(r["factor_seconds"]),5)
                self.assertAlmostEqual(r["median_ratio"],statistics.median(r["explicit_seconds"])/statistics.median(r["factor_seconds"]),places=9)
if __name__=="__main__":unittest.main()
