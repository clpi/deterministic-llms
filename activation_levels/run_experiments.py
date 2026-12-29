"""Run one (approach, task) experiment twice with the same seed.

Writes activation_levels/results/<task>__<approach>.json with the measurements
from run 1 and the determinism check between the two independent runs.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))

APPROACHES = [
    "baseline_relu",
    "baseline_swiglu",
    "shared_spline_controller",
    "basis_mixture",
    "swiglu_tau_gain",
    "per_neuron_lowrank_spline",
    "level_coordinate",
]

TASKS = {
    # 3600 steps = 400 steps on each of the 9 balanced training levels.
    "copy": dict(steps=3600, batch=32, win=12, lr=3e-3),
    "text": dict(steps=3600, batch=16, win=32, lr=3e-3),
}


def get_task(name):
    if name == "copy":
        return M.make_copy_data(seed=0)
    if name == "text":
        path = os.path.join(HERE, "data", "tiny_shakespeare.txt")
        return M.make_text_data(path, seed=0, win=32)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--approach", required=True, choices=APPROACHES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    hp = TASKS[args.task]
    task = get_task(args.task)
    r1 = M.run_training(args.approach, args.task, task, seed=args.seed, **hp)
    r2 = M.run_training(args.approach, args.task, task, seed=args.seed, **hp)

    det = dict(
        param_hash_equal=r1["param_hash"] == r2["param_hash"],
        output_hash_equal=r1["output_hash"] == r2["output_hash"],
        loss_curve_equal=r1["loss_curve_values_hash"] == r2["loss_curve_values_hash"],
        losses_by_level_equal=r1["losses_by_level"] == r2["losses_by_level"],
        run2_param_hash=r2["param_hash"],
        identical=bool(
            r1["param_hash"] == r2["param_hash"]
            and r1["output_hash"] == r2["output_hash"]
            and r1["loss_curve_values_hash"] == r2["loss_curve_values_hash"]
            and r1["losses_by_level"] == r2["losses_by_level"]
        ),
    )
    # Report run-1 training timing only; run 2 is a determinism re-run.
    rec = dict(measurement=r1, determinism=det)
    rec["measurement"].pop("loss_curve_values_hash", None)
    out = args.out or os.path.join(HERE, "results", f"{args.task}__{args.approach}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True)
    print(json.dumps({"task": args.task, "approach": args.approach,
                      "identical": det["identical"],
                      "loss_last20": r1["loss_last20"],
                      "heldout_mean": sum(r1["losses_by_level"][str(l)]
                                          for l in M.HELDOUT_LEVELS) / len(M.HELDOUT_LEVELS),
                      "train_level_mean": sum(r1["losses_by_level"][str(l)]
                                              for l in M.TRAIN_LEVELS) / len(M.TRAIN_LEVELS),
                      "overhead": r1["n_params"], "tps": r1["tokens_per_sec"]}))


if __name__ == "__main__":
    main()
