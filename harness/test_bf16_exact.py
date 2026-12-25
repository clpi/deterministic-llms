"""Record 5035: bf16_exact.compress changes no output bit. Tiny random Qwen3 (tied head, like Qwen3-1.7B-Base)
and Qwen2 bodies (like the reward model) with bfloat16-valued float32 weights: logits, hidden states and
cached incremental steps of the compressed copy equal the original's exactly, in batch 1 and batch 4."""
import copy
import torch
from transformers import Qwen2Config, Qwen2Model, Qwen3Config, Qwen3ForCausalLM
import bf16_exact as BX


def bf16_valued(model):
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).to(torch.float32))
    return model


def check(model, run):
    torch.manual_seed(0)
    a = run(model)
    small = copy.deepcopy(model)
    n, freed = BX.compress(small, torch)
    assert n > 0 and freed > 0
    b = run(small)
    for x, y in zip(a, b):
        assert torch.equal(x, y), (x - y).abs().max()
    return n, freed


def causal(model):
    out = []
    with torch.inference_mode():
        for rows in (1, 4):
            ids = torch.randint(0, 128, (rows, 9), generator=torch.Generator().manual_seed(rows))
            o = model(input_ids=ids, use_cache=True)
            out.append(o.logits)
            past = o.past_key_values
            for t in range(5):
                nxt = o.logits[:, -1].argmax(-1, keepdim=True)
                o = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = o.past_key_values
                out.append(o.logits)
    return out


def body(model):
    out = []
    with torch.inference_mode():
        ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(3))
        o = model(input_ids=ids[:, :7], use_cache=True)
        out.append(o.last_hidden_state)
        o = model(input_ids=ids[:, 7:], past_key_values=o.past_key_values, use_cache=True)
        out.append(o.last_hidden_state)
    return out


def main():
    torch.manual_seed(1)
    gen = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                       max_position_embeddings=256, tie_word_embeddings=True,
                                       attn_implementation="eager")).eval()
    n1 = check(bf16_valued(gen), causal)
    assert gen.lm_head.weight is gen.model.embed_tokens.weight
    prm = Qwen2Model(Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                 attn_implementation="eager")).eval()
    n2 = check(bf16_valued(prm), body)
    # a weight that is not exactly bfloat16 stays float32
    raw = Qwen2Model(prm.config).eval()
    with torch.no_grad():
        for p in raw.parameters():
            p.add_(1e-7)
    assert BX.compress(copy.deepcopy(raw), torch)[0] < n2[0]
    print(f"bf16_exact: identical outputs, {n1[0]} generator and {n2[0]} reward Linear weights in bfloat16")


if __name__ == "__main__":
    main()
