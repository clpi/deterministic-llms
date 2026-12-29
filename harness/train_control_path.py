"""Learn a compact conditional head on the existing A2 features, using TRAIN only."""
import hashlib
import json
from pathlib import Path
import numpy as np
import arch

ROOT = Path(__file__).resolve().parents[1]
Q = 4096
WIDTH = 24


def corpus():
    raw = (ROOT / "tasks/tasks.json").read_bytes()
    contract = json.loads((ROOT / "tasks/CONTROL_PATH.json").read_text())
    if hashlib.sha256(raw).hexdigest() != contract["tasks_sha256"]:
        raise ValueError("corpus identity changed")
    return json.loads(raw)


def setup(data):
    vocab = sorted({t for doc in data["corpus"] for t in doc["ids"]})
    index = {t: i for i, t in enumerate(vocab)}
    cfg = arch.CONFIGS["A2"]
    p = arch.init(cfg, len(vocab) + 1, seed=37)
    return cfg, p, index


def features(data, cfg, p, index):
    xs, ys = [], []
    for doc in data["corpus"]:
        ids = np.array([index[t] for t in doc["ids"]])
        for start in range(0, len(ids)-1, 63):
            window = ids[start:start+64]
            xs.append(arch.full(np, p, cfg, window[:-1], return_hidden=True))
            ys.extend(window[1:])
    return np.concatenate(xs), np.array(ys)


def fit(x, y, vocab, focus, epochs=5):
    rng = np.random.default_rng(51)
    def rand(m, n):
        return rng.normal(0, 1/np.sqrt(m), (m,n)).astype(np.float32)
    # h = relu(x A + b + t s), score = h (W + t D) + c
    arrays = [rand(x.shape[1], WIDTH), np.zeros(WIDTH, 'f'), np.zeros(WIDTH, 'f'),
              rand(WIDTH, vocab), np.zeros((WIDTH, vocab), 'f'), np.zeros(vocab, 'f')]
    m, v = ([np.zeros_like(a) for a in arrays] for _ in range(2))
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for offset in range(0, len(order), 128):
            step += 1
            which = order[offset:offset+128]
            X, Y = x[which], y[which]
            A, b, s, W, D, c = arrays
            t = rng.integers(-1, 2, size=(len(Y), 1)).astype('f')
            z = X @ A + b + t*s
            h = np.maximum(z, 0)
            logits = h @ W + (h*t) @ D + c
            grad = np.exp(logits-logits.max(axis=1, keepdims=True))
            grad /= grad.sum(axis=1, keepdims=True)
            grad[np.arange(len(Y)), Y] -= 1
            grad *= np.where(Y[:,None] == focus, 8**t, 1) / len(Y)
            dz = (grad @ W.T + (t*grad) @ D.T) * (z > 0)
            grams = [X.T @ dz, dz.sum(0), (t*dz).sum(0), h.T @ grad,
                     (t*h).T @ grad, grad.sum(0)]
            for a, g, first, second in zip(arrays, grams, m, v):
                first *= .9
                first += .1*g
                second *= .999
                second += .001*g*g
                a -= .005 * (first/(1-.9**step)) / (np.sqrt(second/(1-.999**step)) + 1e-8)
    return dict(zip(("A","b","s","W","D","c"), arrays))


def quantize(a, scale=Q):
    z = np.rint(np.asarray(a, dtype=np.float64)*scale)
    if not np.isfinite(z).all() or np.max(np.abs(z)) >= 2**30:
        raise ValueError("out of quantization range")
    return z.astype(np.int64)


if __name__ == "__main__":
    import sys
    data = corpus()
    cfg, p, index = setup(data)
    x, y = features(data, cfg, p, index)
    print("TRAIN", x.shape, "vocab", len(index)+1, flush=True)
    head = fit(x,y,len(index)+1,index[13])
    np.savez(sys.argv[1], **head)
    print("trained", sum(a.size for a in head.values()), flush=True)
