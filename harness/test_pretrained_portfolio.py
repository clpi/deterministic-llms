import unittest
import numpy as np
import torch
from transformers import GPT2Config,GPT2LMHeadModel,GPTNeoXConfig,GPTNeoXForCausalLM,LlamaConfig,LlamaForCausalLM
from pretrained_portfolio import realize,rows,generate

class PretrainedPortfolioTests(unittest.TestCase):
    def test_realization_and_generation(self):
        torch.set_num_threads(1);torch.manual_seed(183)
        models=(GPT2LMHeadModel(GPT2Config(vocab_size=31,n_embd=16,n_layer=2,n_head=2,n_positions=32)),
            GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,max_position_embeddings=32)),
            LlamaForCausalLM(LlamaConfig(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=32)))
        ids=torch.tensor([[1,2,3,1,2,3,1,2]])
        for model in models:
            with self.subTest(model=model.config.model_type):
                before=[p.detach().clone() for p in model.parameters()]
                f,h,work=realize(model,"tiny",ids)
                f2,h2,_=realize(model,"tiny",torch.cat((ids[:,:-1],torch.tensor([[7]])),1))
                np.testing.assert_array_equal(f[:,:-1],f2[:,:-1])
                np.testing.assert_array_equal(h[:-1],h2[:-1])
                self.assertEqual(work["layer_calls"],model.config.num_hidden_layers+4)
                self.assertEqual(work["readouts"],5)
                np.testing.assert_allclose(f.sum(-1),1)
                result=rows(f,h,ids[0].numpy(),start=4,share=.03125)
                self.assertEqual(result["count"],4)
                self.assertGreaterEqual(result["min_bound_slack"],-1e-9)
                self.assertEqual(result,rows(f,h,ids[0].numpy(),start=4,share=.03125))
                a=generate(model,"tiny",ids[:,:4],2,projection=True); b=generate(model,"tiny",ids[:,:4],2,projection=True)
                self.assertTrue(torch.equal(a,b)); self.assertEqual(a.shape[1],6)
                for p,v in zip(model.parameters(),before):
                    self.assertTrue(torch.equal(p,v));self.assertIsNone(p.grad)
if __name__=="__main__":unittest.main()
