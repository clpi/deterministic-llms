import copy,json,unittest
from pathlib import Path
from verify_corpus_confirm import read,verify
ROOT=Path(__file__).resolve().parent.parent/"out/pretrained-adaptation"
class ConfirmTests(unittest.TestCase):
    def test_complete(self):
        p=read(ROOT/"CORPUS_FIELD_MANIFEST.json");c=read(ROOT/"CORPUS_CONFIRM_MANIFEST.json")
        result=verify(p,c)
        self.assertEqual(result,json.loads((ROOT/"CORPUS_CONFIRM_AUDIT.json").read_text()))
        self.assertEqual(sum(v["rows"] for k,v in result.items() if k!="document_clustered"),54)
        self.assertEqual(sum(v["replayed_fields"] for k,v in result.items() if k!="document_clustered"),120)
    def test_negative(self):
        p=read(ROOT/"CORPUS_FIELD_MANIFEST.json");c=read(ROOT/"CORPUS_CONFIRM_MANIFEST.json")
        x=copy.deepcopy(c);x["reserve_rows"][0]=p["test_rows"][0]
        with self.assertRaises(ValueError):verify(p,x)
        x=copy.deepcopy(c);next(iter(x["models"].values()))["max_nll_delta"]=1.
        with self.assertRaises(ValueError):verify(p,x)
if __name__=="__main__":unittest.main()
