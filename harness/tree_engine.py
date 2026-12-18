"""Value amendment 22 (tasks/VALUE_AMEND_22.json, record 5025): exact incremental tree engine.

Every node of a step tree has two canonical states, each a pure function of the node's token chain:

  gen   the generator's cache after the prompt and the node's tokens, with the logits of the last
        position: the parent's canonical cache extended by the node's own step tokens in one batch-1
        forward (the root is the prompt, batch 1).
  last  the reward model's state for prepare(problem, the node's whole cut text split into steps),
  re    the reward model's state for prepare(problem, the node's own steps one per line), used to
        reexamine a completed path (amendment 21).
        Each is the parent's state of the same kind, cropped to the longest common prefix of the two
        id sequences and extended by the rest in one batch-1 forward; the reward of every position
        is kept with the state.

Because a state is a pure function of its chain, a state that was evicted is recomputed bit for bit
by replaying the chain from the nearest cached ancestor, so the byte bound of the LRU changes speed
and never output (tested). Children are decoded in one batch per parent: the parent's canonical
cache is repeated once per child, and the per-row samplers and stop rules are those of batch_lm.
"""
import copy
from collections import OrderedDict
import value as V

EOS_IDS = (151643, 151645)


def _nbytes(past, *extra):
    n = sum(t.numel() * t.element_size() for t in extra if t is not None)
    for layer in getattr(past, "layers", []):
        for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if t is not None and hasattr(t, "numel"):
                n += t.numel() * t.element_size()
    return n


def _lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Tree:
    """One search's states. lm: value.HF-like (m, torch, encode, decode); prm: value_stack.PRM-like
    (m a Qwen2Model, w, b, tok, bos, prepare). steps(node) -> list of step strings for kind 'last';
    lines(node) -> list of line strings for kind 're'. Nodes need .parent (None at the root), .step
    (its new tokens), .toks (all its tokens) and a writable .ek (engine key)."""

    def __init__(self, lm, prm, problem, prompt_ids, steps, lines, budget=2 * 1024 ** 3):
        self.lm, self.prm, self.problem, self.torch = lm, prm, problem, lm.torch
        self.steps, self.lines = steps, lines
        self.cache, self.bytes, self.budget, self.keys = OrderedDict(), 0, budget, 0
        torch = self.torch
        self.stats = {"gen_forwards": 0, "gen_tokens": 0, "prm_forwards": 0, "prm_tokens": 0, "replays": 0, "evictions": 0}
        with torch.inference_mode():
            o = lm.m(input_ids=torch.tensor([list(prompt_ids)]), use_cache=True)
        self.root_gen = (len(prompt_ids), o.past_key_values, o.logits[0, -1].float())
        self.stats["gen_forwards"] += 1
        self.stats["gen_tokens"] += len(prompt_ids)
        rid = prm.tok.encode(prm.bos + problem + "\n")
        self.root_prm = self._extend(None, [], [], rid)
        self.seen = set()

    # ------------------------------------------------------------ cache
    def key(self, node):
        if getattr(node, "ek", None) is None:
            self.keys += 1
            node.ek = self.keys
        return node.ek

    def _put(self, k, st, nb):
        self.cache[k] = (st, nb)
        self.bytes += nb
        while self.bytes > self.budget and self.cache:
            _, (_, b) = self.cache.popitem(last=False)
            self.bytes -= b
            self.stats["evictions"] += 1

    def _get(self, kind, node):
        if node.parent is None:
            return self.root_gen if kind == "gen" else self.root_prm
        k = (kind, self.key(node))
        hit = self.cache.get(k)
        if hit is not None:
            self.cache.move_to_end(k)
            return hit[0]
        if k in self.seen:
            self.stats["replays"] += 1
        self.seen.add(k)
        base = self._get(kind, node.parent)
        if kind == "gen":
            st = self._grow_gen(base, list(node.step))
            nb = _nbytes(st[1], st[2])
        else:
            st = self._extend(base[1], base[0], base[2], self.ids(kind, node))
            nb = _nbytes(st[1])
        self._put(k, st, nb)
        return st

    # ------------------------------------------------------------ generator
    def _grow_gen(self, base, ext):
        torch = self.torch
        P, past, logits = base
        if not ext:
            return base
        past = copy.deepcopy(past)
        with torch.inference_mode():
            o = self.lm.m(input_ids=torch.tensor([ext]), past_key_values=past, use_cache=True)
        self.stats["gen_forwards"] += 1
        self.stats["gen_tokens"] += len(ext)
        return P + len(ext), o.past_key_values, o.logits[0, -1].float()

    def grow(self, parents, rngs, stop, max_new, stats=None):
        """One step for each parent node; rows with the same parent are decoded in one batch, groups in
        order of first appearance. Returns per row the generated tokens (sampling as batch_lm)."""
        out = [None] * len(parents)
        groups = OrderedDict()
        for r, p in enumerate(parents):
            groups.setdefault(id(p), (p, []))[1].append(r)
        for p, rows in groups.values():
            res = self._decode(p, [rngs[r] for r in rows], stop, max_new, None if stats is None else [stats[r] for r in rows])
            for r, t in zip(rows, res):
                out[r] = t
        return out

    def _decode(self, p, rngs, stop, max_new, stats):
        torch = self.torch
        P, past0, row0 = self._get("gen", p)
        n = len(rngs)
        past = copy.deepcopy(past0)
        if n > 1:
            if hasattr(past, "batch_repeat_interleave"):
                past.batch_repeat_interleave(n)
            else:
                for layer in past.layers:
                    layer.keys = layer.keys.repeat_interleave(n, 0)
                    layer.values = layer.values.repeat_interleave(n, 0)
        prefix = list(p.toks)
        mask = torch.ones((n, P), dtype=torch.long)
        last = torch.full((n,), P - 1, dtype=torch.long)
        new, done = [[] for _ in range(n)], [False] * n
        with torch.inference_mode():
            logits = row0[None].expand(n, -1).clone()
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
                    whole = prefix + new[r]
                    if v[r] in EOS_IDS or len(whole) >= max_new or stop(new[r], whole):
                        done[r] = True
                if all(done):
                    return new
                nxt = torch.tensor([t[-1] for t in new])[:, None]
                mask = torch.cat([mask, torch.ones((n, 1), dtype=torch.long)], 1)
                last = last + 1
                o = self.lm.m(input_ids=nxt, attention_mask=mask, position_ids=last[:, None], past_key_values=past, use_cache=True)
                self.stats["gen_forwards"] += 1
                self.stats["gen_tokens"] += n
                past, logits = o.past_key_values, o.logits[:, -1].float()

    # ------------------------------------------------------------ reward model
    def ids(self, kind, node):
        parts = self.steps(node) if kind == "last" else self.lines(node)
        if kind == "last":
            return self.prm.prepare(self.problem, "\n".join(parts) if parts else "")
        if not parts:
            return self.root_prm[0], [0] * len(self.root_prm[0])
        return self.prm.prepare(self.problem, "\n".join(parts))

    def _extend(self, past, ids0, rew0, idsflags):
        """State (ids, past, per-position rewards, flags) for ids, from a base state (ids0, past, rew0)."""
        torch, prm = self.torch, self.prm
        if isinstance(idsflags, tuple):
            ids, flags = idsflags
        else:
            ids, flags = idsflags, [0] * len(idsflags)
        L = _lcp(ids0, ids)
        if past is not None and L == len(ids0) == len(ids):
            return ids, past, list(rew0), flags
        if past is not None:
            past = copy.deepcopy(past)
            if L < len(ids0):
                past.crop(L - len(ids0))
        rew = list(rew0[:L])
        if L < len(ids):
            with torch.inference_mode():
                o = prm.m(input_ids=torch.tensor([ids[L:]]), past_key_values=past, use_cache=True)
                h = o.last_hidden_state[0]
                rew += torch.sigmoid(h.float() @ prm.w.T + prm.b).squeeze(-1).tolist()
            past = o.past_key_values
            self.stats["prm_forwards"] += 1
            self.stats["prm_tokens"] += len(ids) - L
        return ids, past, rew, flags

    def prm_last(self, node):
        """Reward at the last step position of the node's whole cut text (amendment 19's score)."""
        ids, _, rew, flags = self._get("last", node)
        pos = [i for i, f in enumerate(flags) if f]
        return rew[pos[-1]] if pos else None

    def prm_lines(self, leaf, lines):
        """Rewards at each of the given non-empty lines' step positions for a completed leaf, extended from
        the leaf parent's 're' state (amendment 21's reexamination)."""
        if not lines:
            return []
        base = self._get("re", leaf.parent)
        ids, flags = self.prm.prepare(self.problem, "\n".join(lines))
        _, _, rew, _ = self._extend(base[1], base[0], base[2], (ids, flags))
        pos = [i for i, f in enumerate(flags) if f]
        return [rew[p] for p in pos[:len(lines)]]
