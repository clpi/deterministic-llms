"""Parametric runtime-level activations for a small deterministic LM.

Levels are a run-time coordinate `level` (default 0.0).  At level 0.0 every
parametric approach reproduces its standard baseline activation exactly:

  baseline_relu                standard ReLU FFN
  baseline_swiglu              standard SwiGLU FFN
  shared_spline_controller     one shared monotone spline per layer; shape
                               coefficients predicted per token by a small
                               controller from the block input and level
  basis_mixture                softmax mixture over (identity, ReLU, SiLU,
                               GELU, tanh) with predicted mixing weights
  swiglu_tau_gain              level-controlled gate temperature and gain on
                               SwiGLU, predicted per token from context
  per_neuron_lowrank_spline    per-neuron monotone spline with a low-rank
                               coefficient factorization
  level_coordinate             level is an explicit coordinate of the model
                               type; per-layer spline slopes are a fixed
                               function of that coordinate (no controller)

All arithmetic is float32 on CPU with one thread, fixed seeds and
torch.use_deterministic_algorithms(True).
"""

from dataclasses import dataclass, replace
import hashlib
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Spline knots: uniform on [-4, 4].  Eight segments, nine knots.
X0, STEP, NSEG = -4.0, 1.0, 8
BASE_SLOPES = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)


def silu(x):
    return x * torch.sigmoid(x)


def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def spline_eval(z, slopes):
    """Evaluate a monotone piecewise-linear spline.

    z: (...,) tensor.  slopes: (..., NSEG) non-negative segment slopes, with
    the same leading shape as z.  Value at the left knot -4 is 0; values at
    the other knots follow from the slopes; outside the knots the end
    segments extend linearly.  With BASE_SLOPES this is exactly ReLU.
    """
    vals = torch.cat([torch.zeros_like(slopes[..., :1]), torch.cumsum(slopes, dim=-1)], dim=-1)
    u = (z - X0) / STEP
    idx = u.floor().clamp(0, NSEG - 1).long()
    idx_u = idx.unsqueeze(-1)
    v0 = torch.gather(vals, -1, idx_u).squeeze(-1)
    sl = torch.gather(slopes, -1, idx_u).squeeze(-1)
    frac = z - (X0 + idx.to(z.dtype) * STEP)
    interior = v0 + frac * sl
    left = vals[..., 0] + (z - X0) * slopes[..., 0]
    right = vals[..., NSEG] + (z - (X0 + NSEG * STEP)) * slopes[..., NSEG - 1]
    return torch.where((z >= X0) & (z <= X0 + NSEG * STEP), interior,
                       torch.where(z < X0, left, right))


# ------------------------------------------------------------------ activations
class SharedSplineAct(nn.Module):
    def __init__(self, d, r=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 1, r), nn.Tanh(), nn.Linear(r, NSEG))
        self.register_buffer("base", BASE_SLOPES.clone())

    def forward(self, z, ctx, level):
        lvl = torch.as_tensor(level, dtype=z.dtype, device=z.device)
        lvf = lvl.expand(ctx.shape[:-1] + (1,))
        g = self.net(torch.cat([ctx, lvf], dim=-1))          # (B,T,NSEG)
        extra = (lvl * lvl) * g * g                          # 0 at level 0
        slopes = self.base + extra                           # (B,T,NSEG)
        slopes = slopes.unsqueeze(-2).expand(*z.shape, NSEG)
        return spline_eval(z, slopes)


class BasisMixtureAct(nn.Module):
    def __init__(self, d, r=16, n_basis=5):
        super().__init__()
        self.n_basis = n_basis
        self.net = nn.Sequential(nn.Linear(d + 1, r), nn.Tanh(), nn.Linear(r, n_basis))

    def forward(self, z, ctx, level):
        lvl = torch.as_tensor(level, dtype=z.dtype, device=z.device)
        lvf = lvl.expand(ctx.shape[:-1] + (1,))
        logits = self.net(torch.cat([ctx, lvf], dim=-1))     # (B,T,5)
        w = torch.softmax(logits, dim=-1)
        basis = torch.stack([z, F.relu(z), silu(z), gelu(z), torch.tanh(z)], dim=-1)
        mix = (basis * w.unsqueeze(-2)).sum(dim=-1)
        alpha = 1.0 - torch.exp(-(lvl * lvl))                # 0 at level 0
        return (1.0 - alpha) * F.relu(z) + alpha * mix


class PerNeuronSplineAct(nn.Module):
    def __init__(self, d, f, rank=2, r=8):
        super().__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(f, rank) * 0.1)
        self.V = nn.Parameter(torch.randn(rank, NSEG) * 0.1)
        self.net = nn.Sequential(nn.Linear(d + 1, r), nn.Tanh(), nn.Linear(r, 1))
        self.register_buffer("base", BASE_SLOPES.clone())

    def forward(self, z, ctx, level):
        lvl = torch.as_tensor(level, dtype=z.dtype, device=z.device)
        lvf = lvl.expand(ctx.shape[:-1] + (1,))
        mod = 1.0 + torch.tanh(self.net(torch.cat([ctx, lvf], dim=-1)))  # (B,T,1)
        C = self.U @ self.V                                    # (F,NSEG), low rank
        amp = (lvl * mod).unsqueeze(-1) * C.unsqueeze(0).unsqueeze(0)    # (B,T,F,NSEG)
        slopes = self.base + amp * amp                         # non-negative, 0 at level 0
        return spline_eval(z, slopes)


class LevelCoordinateAct(nn.Module):
    """Activation whose whole shape is an explicit function of one level
    coordinate stored in the model type.  No controller, no context."""

    def __init__(self, d, f):
        super().__init__()
        self.c = nn.Parameter(torch.randn(NSEG) * 0.1)
        self.register_buffer("base", BASE_SLOPES.clone())

    def slopes_for(self, level):
        extra = (level * level) * (self.c * self.c)            # 0 at level 0
        return self.base + extra

    def forward(self, z, ctx, level):
        slopes = self.slopes_for(level).unsqueeze(0).unsqueeze(0).expand(*z.shape, NSEG)
        return spline_eval(z, slopes)


# ------------------------------------------------------------------ FFN blocks
class ReluFFN(nn.Module):
    def __init__(self, d, f, approach, seed):
        super().__init__()
        self.approach = approach
        self.w1 = nn.Linear(d, f)
        self.w2 = nn.Linear(f, d)
        self.act = None

    def build_act(self, d, f):
        # Built after all shared base weights, under a derived seed, so base
        # weights match across the ReLU-family models.
        if self.approach == "shared_spline_controller":
            self.act = SharedSplineAct(d)
        elif self.approach == "basis_mixture":
            self.act = BasisMixtureAct(d)
        elif self.approach == "per_neuron_lowrank_spline":
            self.act = PerNeuronSplineAct(d, f)
        elif self.approach == "level_coordinate":
            self.act = LevelCoordinateAct(d, f)

    def forward(self, x, level):
        z = self.w1(x)
        if self.act is None:
            h = F.relu(z)
        else:
            h = self.act(z, x, level)
        return self.w2(h)


class SwiGLUFFN(nn.Module):
    def __init__(self, d, f, approach):
        super().__init__()
        self.approach = approach
        self.w1 = nn.Linear(d, f)
        self.w3 = nn.Linear(d, f)
        self.w2 = nn.Linear(f, d)
        self.net = None

    def build_act(self, d, f):
        if self.approach == "swiglu_tau_gain":
            self.r = 8
            self.net = nn.Sequential(nn.Linear(d + 1, self.r), nn.Tanh(), nn.Linear(self.r, 2 * f))

    def forward(self, x, level):
        a = self.w1(x)
        b = self.w3(x)
        if self.net is None:
            return self.w2(silu(a) * b)
        lvl = torch.as_tensor(level, dtype=x.dtype, device=x.device)
        lvf = lvl.expand(x.shape[:-1] + (1,))
        ctrl = self.net(torch.cat([x, lvf], dim=-1))           # (B,T,2F)
        f = a.shape[-1]
        dtau = lvl * ctrl[..., :f]
        dgain = lvl * ctrl[..., f:]
        tau = torch.exp(torch.tanh(dtau))                      # 1 at level 0
        gain = torch.exp(torch.tanh(dgain))                    # 1 at level 0
        return self.w2(gain * silu(tau * a) * b)


# ------------------------------------------------------------------ transformer
@dataclass(frozen=True)
class LevelSpec:
    """Explicit level coordinate of the model type (part of the model value)."""
    level: float = 0.0


@dataclass
class Config:
    vocab: int
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 2
    d_ff: int = 64
    max_len: int = 64


class Block(nn.Module):
    def __init__(self, cfg, approach):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n_heads = cfg.n_heads
        self.ffn_swiglu = approach in ("baseline_swiglu", "swiglu_tau_gain")
        if self.ffn_swiglu:
            self.ffn = SwiGLUFFN(d, cfg.d_ff, approach)
        else:
            self.ffn = ReluFFN(d, cfg.d_ff, approach, seed=0)

    def build_act(self, d, f):
        self.ffn.build_act(d, f)

    def forward(self, x, level):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        k = k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (C // self.n_heads) ** -0.5
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        y = (torch.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(y)
        h = self.ln2(x)
        x = x + self.ffn(h, level)
        return x


class LM(nn.Module):
    def __init__(self, cfg, approach, seed=0):
        super().__init__()
        self.cfg = cfg
        self.approach = approach
        self.spec = LevelSpec(0.0)
        d = cfg.d_model
        torch.manual_seed(seed)
        self.emb = nn.Embedding(cfg.vocab, d)
        self.pos = nn.Embedding(cfg.max_len, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.ln_f = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([Block(cfg, approach) for _ in range(cfg.n_layers)])
        # Shared base weights were created under `seed`.  Now, under a derived
        # seed identical across approaches, build controller / shape params.
        torch.manual_seed(seed + 1000)
        for blk in self.blocks:
            blk.build_act(d, cfg.d_ff)
        torch.manual_seed(seed)

    @property
    def level(self):
        return self.spec.level

    def set_level(self, level):
        # Replace the explicit level coordinate; nothing else changes.
        self.spec = replace(self.spec, level=float(level))

    def forward(self, ids, level=None):
        if level is not None:
            self.set_level(level)
        lv = self.spec.level
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for blk in self.blocks:
            x = blk(x, lv)
        x = self.ln_f(x)
        return x @ self.emb.weight.T

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_hash(self):
        h = hashlib.sha256()
        for k, v in sorted(self.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().contiguous().numpy().tobytes())
        return h.hexdigest()


# ------------------------------------------------------------------ data
def make_copy_data(vocab_src=10, src_len=6, seed=0, n_test=32):
    """Copy task: s0..s5, SEP, s0..s5.  Train batches are fresh random sources;
    the test set is a fixed set of 32 source strings."""
    V = vocab_src + 1  # tokens 0..9, separator = 10
    rng = np.random.default_rng(seed + 999)
    src = rng.integers(0, vocab_src, size=(n_test, src_len))
    seq = np.concatenate([src, np.full((n_test, 1), vocab_src), src], axis=1)
    return dict(vocab=V, test=torch.tensor(seq, dtype=torch.long), src_len=src_len, src_vocab=vocab_src)


def make_text_data(path, seed=0, n_val_windows=16, win=32, max_bytes=None):
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if max_bytes is not None:
        text = text[:max_bytes]
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(ids) * 0.9)
    train_ids, val_ids = ids[:split], ids[split:]
    rng = np.random.default_rng(seed)
    starts = np.linspace(0, len(val_ids) - win - 1, n_val_windows).astype(int)
    val = torch.tensor(np.stack([val_ids[s:s + win] for s in starts]), dtype=torch.long)
    return dict(vocab=len(chars), train_ids=train_ids, val=val, win=win)


def sample_batch(task, kind, batch, win, gen):
    if kind == "copy":
        if gen is None:
            seq = task["test"]
            return seq[:, :-1], seq[:, 1:]
        src = torch.randint(0, task["src_vocab"], (batch, task["src_len"]), generator=gen)
        sep = torch.full((batch, 1), task["src_vocab"], dtype=torch.long)
        seq = torch.cat([src, sep, src], dim=1)
        return seq[:, :-1], seq[:, 1:]
    data = task["train_ids"]
    if gen is None:
        seq = task["val"][:, :win]
    else:
        starts = torch.randint(0, len(data) - win - 1, (batch,), generator=gen).numpy()
        seq = torch.tensor(np.stack([data[s:s + win + 1] for s in starts]), dtype=torch.long)
    return seq[:, :-1], seq[:, 1:]


# ------------------------------------------------------------------ train / eval
# Wider, per-level balanced level schedule: 9 training levels, cycled so
# every level gets the same number of steps (steps must be a multiple of 9).
# Held-out levels are the points between training levels plus outer
# extrapolation at +-2.5.
TRAIN_LEVELS = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
HELDOUT_LEVELS = [-2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.5]


def set_determinism(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def token_loss(logits, yb, kind):
    """Mean next-token loss.  On copy, the first five targets are random
    source tokens (unpredictable), so loss is measured on SEP and the copied
    tokens only (target positions 5..11)."""
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1),
                         reduction="none").reshape(yb.shape)
    if kind == "copy":
        mask = torch.zeros_like(yb, dtype=logits.dtype)
        mask[:, 5:] = 1.0
        return (ce * mask).sum() / mask.sum()
    return ce.mean()


def eval_loss(model, task, kind, level, win=32):
    model.set_level(level)
    with torch.no_grad():
        xb, yb = sample_batch(task, kind, 0, win, None)
        logits = model(xb)
        return float(token_loss(logits, yb, kind))


def output_hash(model, task, kind, levels, win=32):
    h = hashlib.sha256()
    with torch.no_grad():
        xb, _ = sample_batch(task, kind, 0, win, None)
        for lv in levels:
            model.set_level(lv)
            out = model(xb).contiguous().numpy()
            h.update(np.float32(lv).tobytes())
            h.update(out.tobytes())
    return h.hexdigest()


def run_training(approach, task_kind, task, steps, batch, win, lr, seed,
                 train_levels=TRAIN_LEVELS, heldout_levels=HELDOUT_LEVELS):
    set_determinism(seed)
    cfg = Config(vocab=task["vocab"], max_len=max(64, win + 1))
    model = LM(cfg, approach, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed + 17)
    loss_curve = []
    grad_norms = []
    t0 = time.perf_counter()
    tokens = 0
    for step in range(steps):
        lv = train_levels[step % len(train_levels)]
        model.set_level(lv)
        xb, yb = sample_batch(task, task_kind, batch, win, gen)
        logits = model(xb)
        loss = token_loss(logits, yb, task_kind)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum())
        gn = math.sqrt(sq)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_curve.append(float(loss.detach()))
        grad_norms.append(gn)
        tokens += xb.numel()
    train_seconds = time.perf_counter() - t0

    # Evaluation at all levels on the fixed test/val set (no retraining).
    eval_levels = sorted(set(train_levels) | set(heldout_levels))
    losses = {lv: None for lv in eval_levels}
    for lv in eval_levels:
        losses[lv] = eval_loss(model, task, task_kind, lv, win)
    # Verify on-the-fly change: same weights, level 0 vs 0.5 outputs differ
    # (for parametric approaches; baselines ignore level).
    xb0, _ = sample_batch(task, task_kind, 0, win, None)
    with torch.no_grad():
        model.set_level(0.0); l0 = model(xb0)
        model.set_level(0.5); l1 = model(xb0)
        level_delta = float((l1 - l0).abs().mean())
    # Explicit-coordinate update law check (trivial for any pure function of
    # the coordinate, recorded as a measurement).
    model.set_level(0.75)
    o_a = model(xb0).detach().clone()
    model.set_level(0.0)
    model.set_level(0.75)
    o_b = model(xb0).detach().clone()
    coord_exact = bool(torch.equal(o_a, o_b))

    gn = np.array(grad_norms)
    return dict(
        approach=approach, task=task_kind, seed=seed, steps=steps, batch=batch, win=win, lr=lr,
        n_params=model.n_params(),
        train_seconds=round(train_seconds, 3),
        tokens_per_sec=round(tokens / train_seconds, 1),
        steps_per_sec=round(steps / train_seconds, 2),
        loss_first=round(loss_curve[0], 4),
        loss_quarter=round(float(np.mean(loss_curve[max(0, steps // 4 - 10):steps // 4 + 10])), 4),
        loss_half=round(float(np.mean(loss_curve[max(0, steps // 2 - 10):steps // 2 + 10])), 4),
        loss_last20=round(float(np.mean(loss_curve[-20:])), 4),
        loss_curve=[round(x, 5) for x in loss_curve[::max(1, steps // 40)]],
        losses_by_level={str(k): round(v, 4) for k, v in losses.items()},
        level_delta_0_vs_05=round(level_delta, 5),
        coord_exact=coord_exact,
        grad_norm=dict(
            mean=round(float(gn.mean()), 4),
            std=round(float(gn.std()), 4),
            median=round(float(np.median(gn)), 4),
            max=round(float(gn.max()), 4),
            p95=round(float(np.percentile(gn, 95)), 4),
            max_over_median=round(float(gn.max() / max(np.median(gn), 1e-12)), 2),
            cv=round(float(gn.std() / max(gn.mean(), 1e-12)), 3),
            any_nonfinite=bool(not np.all(np.isfinite(gn))),
        ),
        param_hash=model.param_hash(),
        output_hash=output_hash(model, task, task_kind, eval_levels, win),
        loss_curve_values_hash=hashlib.sha256(np.array(loss_curve, dtype=np.float64).tobytes()).hexdigest(),
    )


def check_default_equivalence():
    """At level 0 each parametric activation must equal its baseline."""
    torch.manual_seed(0)
    z = torch.randn(4, 5, 16)
    ctx = torch.randn(4, 5, 32)
    relu_ref = F.relu(z)
    out = {}
    for name, act in [
        ("shared_spline_controller", SharedSplineAct(32)),
        ("basis_mixture", BasisMixtureAct(32)),
        ("per_neuron_lowrank_spline", PerNeuronSplineAct(32, 16)),
        ("level_coordinate", LevelCoordinateAct(32, 16)),
    ]:
        out[name] = float((act(z, ctx, 0.0) - relu_ref).abs().max())
    # SwiGLU tau/gain at level 0 must equal plain SwiGLU with the same weights.
    torch.manual_seed(1)
    base = SwiGLUFFN(32, 16, "baseline_swiglu")
    lev = SwiGLUFFN(32, 16, "swiglu_tau_gain")
    lev.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith("net.")}, strict=False)
    x = torch.randn(4, 5, 32)
    out["swiglu_tau_gain"] = float((lev(x, 0.0) - base(x, 0.0)).abs().max())
    return out
