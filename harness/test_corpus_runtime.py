import unittest
import numpy as np
from corpus_field import SuffixAtlas,BASE_GROUPS
from corpus_runtime import Runtime,pretrained_conditional

class RuntimeTests(unittest.TestCase):
    def test_transactions_and_generated_evidence(self):
        a=SuffixAtlas([[0,1,2,3],[1,2,3,0],[1,2,4,1]],5)
        ix=BASE_GROUPS["all"];cfg=dict(indices=ix,selected=0,choices=[dict(prior=[1/len(ix)]*len(ix),mode="share")])
        p=np.array([.1,.2,.1,.5,.1])
        def conditional(ids):return np.roll(p,len(ids)%5)
        r=Runtime(a,np.ones(5),cfg,conditional);r.initialize(1)
        q=r.predict();r.cancel();np.testing.assert_array_equal(r.predict(),q)
        self.assertAlmostEqual(r.reveal(2),-np.log(q[2]),places=12)
        weights=r.evidence.weights.copy();counts=r.state.expected.copy();seen=r.state.prefix.copy()
        ans=r.generate(3);self.assertEqual(len(ans),3)
        np.testing.assert_array_equal(weights,r.evidence.weights);np.testing.assert_array_equal(counts,r.state.expected)
        self.assertEqual(r.state.prefix,seen);self.assertEqual(r.state.context,seen+ans)
        r.predict();r.reveal(3)
        self.assertEqual(r.state.segments,[[1,2],[3]])
    def test_branch_verifier_isolation(self):
        a=SuffixAtlas([[0,1,2],[0,2,1],[0,1,1]],3)
        cfg=dict(indices=[0],selected=0,choices=[dict(prior=[1.],mode="bayes")])
        p=np.array([.1,.6,.3]);r=Runtime(a,np.ones(3),cfg,lambda ids:p)
        r.initialize(0)
        result=r.verify(((1,1),(1,2),(2,1)),lambda x: x[0]+x[1]==3,max_nodes=8,max_checks=4)
        self.assertEqual(result["status"],"accepted");self.assertEqual(result["tokens"],[1,2])
        self.assertEqual(r.state.context,[0]);self.assertEqual(r.state.prefix,[0]);self.assertIsNone(r.pending)
        np.testing.assert_array_equal(r.branch_distribution((2,)),p)
    def test_actual_decoder_binding(self):
        import torch
        from transformers import GPT2Config,GPT2LMHeadModel
        torch.manual_seed(0)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=11,n_positions=16,n_embd=8,n_layer=1,n_head=1,bos_token_id=1,eos_token_id=2)).eval()
        a=SuffixAtlas([[1,2,3,4],[2,3,6],[1,2,5]],11)
        ix=BASE_GROUPS["all"];cfg=dict(indices=ix,selected=0,choices=[dict(prior=[1/len(ix)]*len(ix),mode="share")])
        r=Runtime(a,np.ones(11),cfg,pretrained_conditional(model));r.initialize(1)
        before=r.predict();r.cancel();np.testing.assert_array_equal(before,r.predict())
        r.reveal(2);r2=Runtime(a,np.ones(11),cfg,pretrained_conditional(model));r2.initialize(1);r2.predict();r2.reveal(2)
        self.assertEqual(r.generate(3),r2.generate(3))
if __name__=="__main__":unittest.main()
