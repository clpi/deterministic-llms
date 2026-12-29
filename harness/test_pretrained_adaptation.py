"""Offline actual HF model implementations on tiny configs; no checkpoint IO."""
import unittest
import torch
from transformers import GPT2Config,GPT2LMHeadModel,GPTNeoXConfig,GPTNeoXForCausalLM,LlamaConfig,LlamaForCausalLM
from activation_runtime import Frame,WeightEdit,WeightFactor
from adaptive_compute import Axis,Atlas,State,optimize
from parametric_activation import Plan,Rule
from computation_controls import Control
from pretrained_adaptation import PretrainedAtlas,FrozenPrefix,PretrainedProblem,GradientStep,ProfileMemory

class TorchAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        self.models=(
            GPT2LMHeadModel(GPT2Config(vocab_size=31,n_embd=16,n_layer=2,n_head=2,n_positions=32)),
            GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,max_position_embeddings=32)),
            LlamaForCausalLM(LlamaConfig(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=32)))
        self.ids=torch.tensor([[1,2,3,4,5,6,7,8]])
    def test_zero_and_suffix_and_gradient(self):
        for model in self.models:
            with self.subTest(model=model.config.model_type):
                model.eval()
                atlas=Atlas((Axis("a",-256,256,Frame(Plan((Rule("shift",64,layer=1),)),controls=(Control("attention",64,1),))),
                             Axis("readout",-128,128,Frame(controls=(Control("output",64),))),
                             Axis("global",-128,128,Frame(Plan((Rule("gain",32),))))))
                original=[p.detach().clone() for p in model.parameters()]
                r=PretrainedAtlas(model,atlas,"test")
                with torch.no_grad():
                    expected=model(input_ids=self.ids,use_cache=False).logits.float()
                    self.assertTrue(torch.equal(r.logits(self.ids,(0,0,0)),expected))
                    cut=FrozenPrefix(r,self.ids)
                    for state in [(0,0,0),(64,0,0),(0,64,0),(0,0,64),(64,64,0)]:
                        actual=cut.logits(state)
                        cold=r.logits(self.ids,state)
                        self.assertTrue(torch.equal(actual,cold), (model.config.model_type,state,(actual-cold).abs().max()))
                problem=PretrainedProblem(r,self.ids,4)
                g=problem.gradient((0,0,0))
                self.assertTrue(all(torch.isfinite(torch.tensor(g))))
                _,_,receipt=optimize(PretrainedProblem(r,self.ids,4),State((0,0,0)),budget=5,proposals=(GradientStep(32),))
                self.assertLessEqual(receipt["result"],receipt["baseline"])
                for p,before in zip(model.parameters(),original):
                    self.assertTrue(torch.equal(p,before));self.assertIsNone(p.grad)
    def test_profiled_memory_causality_and_admission(self):
        for m in self.models:
            atlas=Atlas((Axis("memory",0,160,Frame(controls=(Control("lexical_memory",256),))),
                         Axis("output",-128,128,Frame(controls=(Control("output",128),)))))
            r=PretrainedAtlas(m,atlas,"test")
            ids=torch.tensor([[1,2,3,1,2,3,1,2,3,1]])
            with torch.no_grad():
                row=r.logits(ids,(32,0))
                changed=ids.clone();changed[0,-1]=4
                self.assertTrue(torch.equal(row[:,:-1],r.logits(changed,(32,0))[:,:-1]))
                cut=FrozenPrefix(r,ids)
                self.assertTrue(torch.equal(cut.logits((32,64)),r.logits(ids,(32,64))))
            p=PretrainedProblem(r,ids,5,robust=True)
            _,state,receipt=optimize(p,State((0,0)),budget=5,proposals=(ProfileMemory(0),GradientStep(16)),scales=())
            self.assertEqual(receipt["work"]["profile_points"],161)
            self.assertLessEqual(receipt["result"],receipt["baseline"])
            # Entire finite conditional lattice, against actual forward
            # observations. The proposed tick may tie within rounding.
            self.assertTrue(0<=state[0]<=160)

    def test_refuse_unsupported_and_weight_effect(self):
        m=self.models[2]
        with self.assertRaises(ValueError):
            PretrainedAtlas(m,Atlas((Axis("bad",0,256,Frame(controls=(Control("routing",1),))),)),"m")
        name="model.layers.1.mlp.down_proj"
        module=dict(m.named_modules())[name]
        a=(256,)+(0,)*(module.weight.shape[0]-1);b=(256,)+(0,)*(module.weight.shape[1]-1)
        atlas=Atlas((Axis("rank",0,256,Frame(factors=(WeightFactor(name,a,b,64),),weights=(WeightEdit(name,1,32),))),))
        r=PretrainedAtlas(m,atlas,"m")
        with torch.no_grad():
            base=r.logits(self.ids,(0,));changed=r.logits(self.ids,(256,))
            self.assertFalse(torch.equal(base,changed))
            self.assertTrue(torch.equal(FrozenPrefix(r,self.ids).logits((256,)),changed))

if __name__=="__main__":unittest.main()
