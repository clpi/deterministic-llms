import copy
import unittest
from verify_pretrained_adaptation import load,verify

class ResultTest(unittest.TestCase):
    def test_campaigns_and_tampering(self):
        a=load("out/pretrained-adaptation/INITIAL.json");b=load("out/pretrained-adaptation/RESULTS.json")
        c=load("tasks/PRETRAINED_ADAPTATION_V1.json");d=load("tasks/PRETRAINED_ADAPTATION.json")
        self.assertTrue(verify(a,c));self.assertTrue(verify(b,d))
        self.assertFalse(set(a["selected_rows"])&set(b["selected_rows"]))
        broken=copy.deepcopy(b)
        key=next(iter(broken["models"]))
        broken["models"][key]["summary"]["frozen"]["nll"]-=1
        with self.assertRaises(ValueError):verify(broken,d)

if __name__=="__main__":unittest.main()
