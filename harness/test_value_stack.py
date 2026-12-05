"""Checks for value_stack.py (amendment 17): the reward-model input matches the reference
prepare_input of skywork-o1-prm-inference on a stub tokenizer (one id per character)."""
import value_stack as ST


class Tok:
    def encode(self, s):
        return [ord(c) for c in s]


p = ST.PRM.__new__(ST.PRM)
p.tok, p.bos, p.step_id = Tok(), "<B>", ord("\n")


def reference(problem, response, tokenizer, step_token, bos):
    """model_utils/io_utils.prepare_input, transcribed (bos passed in)."""
    prompt_ids = tokenizer.encode(bos + problem + "\n")
    response_ids, reward_flags = [], [0] * len(prompt_ids)
    step_token_id = tokenizer.encode(step_token)[-1]
    for step in response.split(step_token):
        step_ids = tokenizer.encode(step) if step != "" else []
        step_ids += [step_token_id]
        flag = [0] * len(step_ids)
        flag[-1] = 1
        response_ids.extend(step_ids)
        reward_flags.extend(flag)
    return prompt_ids + response_ids, reward_flags


for q, r in (("2+2?", "Two plus two.\nIs 4.\nThe answer is 4."), ("q", ""), ("q", "a\n\nb\n")):
    assert p.prepare(q, r) == reference(q, r, Tok(), "\n", "<B>"), (q, r)
ids, flags = p.prepare("q", "a\nb")
assert sum(flags) == 2 and flags[-1] == 1
print("ok")
