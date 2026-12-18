"""Many continuations of one prompt decoded together (value amendment 20, log record 5017).

The prompt is run once; its cache is repeated for every row. Each row continues from its own
prefix (possibly empty), padded in the middle (between prompt and prefix) so that every row's
real tokens keep their true positions. Each row samples with its own numpy generator exactly as
value.sample / numpy's Generator.choice(p=...) do (first index whose normalised cumulative
probability at T=0.7 exceeds u = rng.random()); greedy rows take the argmax and draw nothing.
A row stops when stop(new_tokens, all_tokens) says so; the token that triggers the stop is kept.
"""
import copy
import value as V

EOS_IDS = (151643, 151645)


class BatchLM:
    def __init__(self, lm):
        """lm: a value.HF (or anything with .m, .tok, .torch, .encode, .decode)."""
        self.lm, self.torch, self.m = lm, lm.torch, lm.m
        self.encode, self.decode = lm.encode, lm.decode
        self.pad = EOS_IDS[0]

    def prompt_state(self, ids):
        with self.torch.inference_mode():
            o = self.m(input_ids=self.torch.tensor([list(ids)]), use_cache=True)
        return len(ids), o.logits[0, -1].float(), o.past_key_values

    def _repeat(self, past, n):
        past = copy.deepcopy(past)
        if hasattr(past, "batch_repeat_interleave"):
            past.batch_repeat_interleave(n)
            return past
        for layer in past.layers:                                   # transformers cache layers
            layer.keys = layer.keys.repeat_interleave(n, 0)
            layer.values = layer.values.repeat_interleave(n, 0)
        return past

    def continue_many(self, state, prefixes, rngs, stop, max_new, stats=None):
        """state: prompt_state(...); prefixes: token lists; rngs: numpy generators or None (greedy).
        Returns per row the tokens it generated (not including its prefix).
        stats: optional list of n lists; row r receives, per generated token, (entropy, chosen log-probability)
        of the temperature-1 distribution in millinats, rounded (amendment 21). Tokens do not depend on it."""
        torch = self.torch
        P, row0, past0 = state
        n = len(prefixes)
        if n == 0:
            return []
        past = self._repeat(past0, n)
        L = max(len(p) for p in prefixes)
        mask = torch.ones((n, P + L), dtype=torch.long)
        last = torch.full((n,), P - 1, dtype=torch.long)
        with torch.inference_mode():
            if L:
                ids = torch.full((n, L), self.pad, dtype=torch.long)
                pos = torch.full((n, L), P, dtype=torch.long)
                for r, p in enumerate(prefixes):
                    k = L - len(p)
                    mask[r, P:P + k] = 0
                    if p:
                        ids[r, k:] = torch.tensor(p)
                        pos[r, k:] = torch.arange(P, P + len(p))
                    last[r] = P + len(p) - 1
                o = self.m(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True)
                past = o.past_key_values
                logits = torch.stack([o.logits[r, -1].float() if prefixes[r] else row0 for r in range(n)])
            else:
                logits = row0[None].expand(n, -1).clone()
            new = [[] for _ in range(n)]
            done = [False] * n
            while True:
                lg = logits.double()
                am = lg.argmax(-1)
                pr = torch.softmax(lg / V.TEMP, -1)
                cdf = pr.cumsum(-1)
                cdf = cdf / cdf[:, -1:]
                u = torch.tensor([g.random() if g is not None and not d else 0.0 for g, d in zip(rngs, done)], dtype=torch.float64)
                drawn = torch.searchsorted(cdf, u[:, None], right=True)[:, 0].clamp(max=lg.shape[-1] - 1)
                v = [int(am[r]) if rngs[r] is None else int(drawn[r]) for r in range(n)]
                if stats is not None:
                    ls = torch.log_softmax(lg, -1)
                    ent = -(ls.exp() * ls).sum(-1)
                for r in range(n):
                    if done[r]:
                        continue
                    new[r].append(v[r])
                    if stats is not None:
                        stats[r].append((round(1000 * float(ent[r])), round(1000 * float(ls[r, v[r]]))))
                    whole = list(prefixes[r]) + new[r]
                    if v[r] in EOS_IDS or len(whole) >= max_new or stop(new[r], whole):
                        done[r] = True
                if all(done):
                    return new
                nxt = torch.tensor([t[-1] if t else self.pad for t in new])[:, None]
                mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long)], 1)
                last = last + 1
                o = self.m(input_ids=nxt, attention_mask=mask, position_ids=last[:, None], past_key_values=past, use_cache=True)
                past, logits = o.past_key_values, o.logits[:, -1].float()
