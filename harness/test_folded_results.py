"""Offline publication and negative controls for the folded benchmark."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from report_folded import ROOT,report


class Publication(unittest.TestCase):
    def test_frozen_evidence(self):
        source = ROOT/"out/folded"
        self.assertEqual(report(source),(source/"RESULTS.md").read_text())
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)/"evidence"
            shutil.copytree(source,work)
            for suffix,tamper in [
                ("reference",lambda x:x["rows"][0]["tokens"].pop()),
                ("deep",lambda x:x["rows"].pop()),
                ("controls",lambda x:x["rows"][0]["methods"]["gain"].update(nll_sum=1)),
                ("folded",lambda x:x["warp"].update(selected=-1)),
                ("recipe",lambda x:x.update(channels="")),
                ("switch",lambda x:x["programs"]["inverse"]["matches"].pop()),
                ("switch",lambda x:x.update(matched_logits=7)),
                ("suffix",lambda x:x["rows"][32]["tokens"].pop()),
                ("suffix",lambda x:x["heads"]["256"]["coefficients"].pop()),
                ("transfer",lambda x:x["campaigns"]["ADMITTED"]["rows"][0].update(replay_error=1)),
                ("transfer",lambda x:x["campaigns"]["ADMITTED"]["rows"].pop()),
                ("transfer",lambda x:x["campaigns"]["CORPUS_FIELD"]["rows"][0]
                 ["archived"]["frozen"].update(correct=0)),
            ]:
                path = work/f"pythia-70m-{suffix}.json"
                obj = json.loads(path.read_text())
                tamper(obj)
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    report(work)
                shutil.copy(source/path.name,path)


if __name__=="__main__":
    unittest.main()
