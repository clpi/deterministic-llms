"""Build the markdown result tables from results/*.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

APPROACHES = [
    "baseline_relu",
    "baseline_swiglu",
    "shared_spline_controller",
    "basis_mixture",
    "swiglu_tau_gain",
    "per_neuron_lowrank_spline",
    "level_coordinate",
]
TRAIN_LEVELS = [-1.0, -0.5, 0.0, 0.5, 1.0]
HELDOUT_LEVELS = [-0.75, -0.25, 0.25, 0.75, 1.5]


def load(task):
    out = {}
    for a in APPROACHES:
        p = os.path.join(RES, f"{task}__{a}.json")
        if os.path.exists(p):
            out[a] = json.load(open(p))
    return out


def fmt(x, n=4):
    return f"{x:.{n}f}"


def main():
    tp = {}
    tpath = os.path.join(RES, "throughput.json")
    if os.path.exists(tpath):
        tp = json.load(open(tpath))
    deq = {}
    dpath = os.path.join(RES, "default_equivalence.json")
    if os.path.exists(dpath):
        deq = json.load(open(dpath))
    lines = []
    for task in ("copy", "text"):
        data = load(task)
        if not data:
            continue
        base_params = data["baseline_relu"]["measurement"]["n_params"]
        sw_params = data["baseline_swiglu"]["measurement"]["n_params"]
        lines.append(f"\n## Task: {task}\n")
        lines.append("| Approach | Params | Overhead vs ReLU base | Param hash (run1) | Default eq. | Loss first | Loss 25% | Loss 50% | Loss last20 | Test L=0 | Train-level mean | Held-out mean | Held-out gap | Grad norm mean | Grad norm max | Grad norm CV | Tokens/s (copy, 1 proc) | Determinism |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for a in APPROACHES:
            if a not in data:
                continue
            r = data[a]
            m = r["measurement"]
            det = r["determinism"]
            tr_mean = sum(m["losses_by_level"][str(l)] for l in TRAIN_LEVELS) / len(TRAIN_LEVELS)
            ho_mean = sum(m["losses_by_level"][str(l)] for l in HELDOUT_LEVELS) / len(HELDOUT_LEVELS)
            tps = tp.get(a, {}).get("tokens_per_sec", m["tokens_per_sec"])
            np_ = m["n_params"]
            pct = 100.0 * (np_ - base_params) / base_params
            lines.append(
                f"| {a} | {np_} | {np_ - base_params:+d} ({pct:+.2f}%) | `{m['param_hash'][:12]}` | {fmt(deq.get(a, 0.0))} | "
                f"{fmt(m['loss_first'])} | {fmt(m['loss_quarter'])} | {fmt(m['loss_half'])} | {fmt(m['loss_last20'])} | "
                f"{fmt(m['losses_by_level']['0.0'])} | {fmt(tr_mean)} | {fmt(ho_mean)} | {fmt(ho_mean - tr_mean)} | "
                f"{fmt(m['grad_norm']['mean'], 3)} | {fmt(m['grad_norm']['max'], 3)} | {fmt(m['grad_norm']['cv'], 3)} | "
                f"{tps:.0f} | {det['identical']} |"
            )
        lines.append("")
        lines.append("### Per-level test loss (levels held out are marked *)\n")
        lvls = [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
        lvls = [l for l in lvls if str(float(l)) in data["baseline_relu"]["measurement"]["losses_by_level"]]
        lines.append("| Approach | " + " | ".join(
            (f"*{l:+.2f}*" if l in HELDOUT_LEVELS else f"{l:+.2f}") for l in lvls) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in lvls) + " |")
        for a in APPROACHES:
            if a not in data:
                continue
            lb = data[a]["measurement"]["losses_by_level"]
            lines.append(f"| {a} | " + " | ".join(fmt(lb[str(float(l))]) for l in lvls) + " |")
    md = "\n".join(lines)
    with open(os.path.join(RES, "summary.md"), "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
