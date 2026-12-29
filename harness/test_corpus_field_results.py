import copy,json,unittest
from pathlib import Path
from pack_corpus_evidence import unpack
from verify_corpus_field import audit
ROOT=Path(__file__).resolve().parent.parent/"out/pretrained-adaptation"
class EvidenceTests(unittest.TestCase):
    def test_archived_campaign(self):
        d=unpack(ROOT/"CORPUS_FIELD_MANIFEST.json")
        actual=audit(d)
        self.assertEqual(actual,json.loads((ROOT/"CORPUS_FIELD_AUDIT.json").read_text()))
        self.assertEqual(len(actual),3)
        self.assertEqual(sum(x["rows"] for x in actual.values()),24)
    def test_negative_controls(self):
        d=unpack(ROOT/"CORPUS_FIELD_MANIFEST.json")
        x=copy.deepcopy(d);x["test_rows"][0]=x["excluded_test_rows"][0]
        with self.assertRaises(ValueError):audit(x)
        x=copy.deepcopy(d);m=next(iter(x["models"].values()));m["rows"][0]["methods"]["field_all"]["loss_micro"][0]+=1000
        with self.assertRaises(ValueError):audit(x)
        x=copy.deepcopy(d);m=next(iter(x["models"].values()));c=m["configs"]["all"];c["selected"]=(c["selected"]+1)%len(c["choices"])
        with self.assertRaises(ValueError):audit(x)
if __name__=="__main__":unittest.main()
