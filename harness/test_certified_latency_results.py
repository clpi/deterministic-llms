import copy,json,unittest
from pathlib import Path
from verify_certified_latency import audit
ROOT=Path(__file__).resolve().parent.parent/"out/pretrained-adaptation"
class LatencyTests(unittest.TestCase):
    def test_results(self):
        d=json.loads((ROOT/"CERTIFIED_LATENCY.json").read_text());r=audit(d)
        self.assertEqual(r,json.loads((ROOT/"CERTIFIED_LATENCY_AUDIT.json").read_text()))
        self.assertEqual(sum(x["same_decisions"] for x in r.values()),24)
    def test_negative(self):
        d=json.loads((ROOT/"CERTIFIED_LATENCY.json").read_text())
        x=copy.deepcopy(d);next(iter(x["models"].values()))["rows"][0]["trials"][0]["lazy"]["result"]["token"]+=1
        with self.assertRaises(ValueError):audit(x)
if __name__=="__main__":unittest.main()
