import copy,json,unittest
from pathlib import Path
from verify_joint_computation import read,audit
ROOT=Path(__file__).resolve().parent.parent/"out/pretrained-adaptation"
class JointEvidenceTests(unittest.TestCase):
    def test_joint_archive(self):
        d=read(ROOT/"JOINT_COMPUTATION_MANIFEST.json");report=audit(d)
        self.assertEqual(report,json.loads((ROOT/"JOINT_COMPUTATION_AUDIT.json").read_text()))
        self.assertEqual(sum(x["rows"] for x in report.values()),12)
        self.assertEqual(sum(x["certified_worlds"]["decisions"] for x in report.values()),768)
    def test_fit_archive(self):
        d=read(ROOT/"RESPONSE_FIT_MANIFEST.json");report=audit(d)
        self.assertEqual(report,json.loads((ROOT/"RESPONSE_FIT_AUDIT.json").read_text()))
        self.assertEqual(sum(x["rows"] for x in report.values()),12)
    def test_negative(self):
        d=read(ROOT/"JOINT_COMPUTATION_MANIFEST.json")
        x=copy.deepcopy(d);m=next(iter(x["models"].values()))
        m["rows"][0]["methods"]["all"]["certified_argmax"][0]["evaluated"]=0
        with self.assertRaises(ValueError):audit(x)
        x=copy.deepcopy(d);m=next(iter(x["models"].values()))
        m["rows"][0]["methods"]["meta"]["regret_bound"]["all"]=-1
        with self.assertRaises(ValueError):audit(x)
if __name__=="__main__":unittest.main()
