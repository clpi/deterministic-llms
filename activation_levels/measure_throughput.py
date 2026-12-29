"""Sequential, single-process throughput measurement (tokens/s, train step).

Uses the same small model on the copy task for every approach, 80 training
steps after 5 warm-up steps, one thread, fixed seed.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
from run_experiments import APPROACHES

HERE = os.path.dirname(os.path.abspath(__file__))


def measure(approach, steps=80, warm=5, batch=32, win=12):
    task = M.make_copy_data(seed=0)
    M.set_determinism(0)
    cfg = M.Config(vocab=task["vocab"], max_len=64)
    m = M.LM(cfg, approach, seed=0)
    opt = __import__("torch").optim.AdamW(m.parameters(), lr=3e-3)
    gen = __import__("torch").Generator().manual_seed(17)
    t0 = None
    for s in range(steps + warm):
        if s == warm:
            t0 = time.perf_counter()
        m.set_level(M.TRAIN_LEVELS[s % len(M.TRAIN_LEVELS)])
        xb, yb = M.sample_batch(task, "copy", batch, win, gen)
        logits = m(xb)
        loss = __import__("torch").nn.functional.cross_entropy(
            logits.reshape(-1, cfg.vocab), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    dt = time.perf_counter() - t0
    return dict(tokens_per_sec=round(steps * batch * win / dt, 1),
                steps_per_sec=round(steps / dt, 1),
                n_params=m.n_params())


if __name__ == "__main__":
    out = {}
    for a in APPROACHES:
        out[a] = measure(a)
        print(a, out[a], flush=True)
    with open(os.path.join(HERE, "results", "throughput.json"), "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
