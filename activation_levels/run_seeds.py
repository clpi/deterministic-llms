"""Run one (task, approach, seed) once for multi-seed spread checks.

Writes results/seeds/<task>__<approach>__seed<seed>.json with held-out and
train-level means plus the main loss metrics.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
from run_experiments import TASKS, get_task

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--approach", required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    hp = TASKS[args.task]
    task = get_task(args.task)
    r = M.run_training(args.approach, args.task, task, seed=args.seed, **hp)
    lb = r["losses_by_level"]

    def mean(xs):
        return sum(xs) / len(xs)

    rec = dict(
        task=args.task,
        approach=args.approach,
        seed=args.seed,
        heldout_mean=mean([lb[str(l)] for l in M.HELDOUT_LEVELS]),
        train_level_mean=mean([lb[str(l)] for l in M.TRAIN_LEVELS]),
        loss_last20=r["loss_last20"],
        losses_by_level=lb,
        param_hash=r["param_hash"],
        grad_norm=r["grad_norm"],
        n_params=r["n_params"],
    )
    outdir = os.path.join(HERE, "results", "seeds")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{args.task}__{args.approach}__seed{args.seed}.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True)
    print(json.dumps({"task": args.task, "approach": args.approach, "seed": args.seed,
                      "heldout_mean": round(rec["heldout_mean"], 6),
                      "train_level_mean": round(rec["train_level_mean"], 6)}))


if __name__ == "__main__":
    main()
