import unittest
from verified_portfolio_search import search

class SearchTests(unittest.TestCase):
    def test_globally_best_verified_not_greedy(self):
        language=((0,),(0,0),(1,0),(1,1))
        dist={():[.6,.4],(0,):[.1,.9],(1,):[.8,.2]}
        out=search(language,dist.__getitem__,lambda p:p!=(0,),max_nodes=5,max_checks=5)
        self.assertEqual(out["status"],"accepted");self.assertEqual(out["tokens"],[1,0])
        self.assertEqual(out["expanded"],3)
    def test_budget_is_not_unsat(self):
        lang=((0,),(1,))
        r=search(lang,lambda _: [.7,.3],lambda p:p==(1,),max_nodes=1,max_checks=1)
        self.assertEqual(r["status"],"incomplete")
        r=search(lang,lambda _: [.7,.3],lambda _:False,max_nodes=1,max_checks=2)
        self.assertEqual(r["status"],"exhausted")
    def test_zero_mass_is_still_finite_language(self):
        r=search(((0,),(1,)),lambda _: [1.,0.],lambda p:p==(1,),max_nodes=1,max_checks=2)
        self.assertEqual(r["status"],"accepted")
        self.assertEqual(r["tokens"],[1])
if __name__=="__main__":unittest.main()
