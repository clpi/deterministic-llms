"""Freeze on even-index questions, evaluate once on odd-index questions.

Usage: python frozen_holdout.py OUTFILE STACKDIR VERIFYDIR FRESHDIR [MATHDIR]

Consumes the stored generation/checker/reward observations without new model
generation. This is an exploratory internal holdout on a reused benchmark,
not fresh external confirmation. No pooled significance is calculated.
"""
import copy
import hashlib
import json
import os
import sys

import numpy as np

import evaluation_integrity as E
import stack_score as SS
import value as V
import value_certify as K


PROTOCOL = "prlm-frozen-even-odd-holdout-v1"


def fingerprint(value):
    return hashlib.sha256(E.canonical(value).encode()).hexdigest()


def implementation_identity():
    paths = [__file__] + [module.__file__ for module in (SS, SS.S, SS.W, K, V)]
    return {os.path.basename(path): V.sha256_file(path) for path in paths}


def _pack_model(model):
    return None if model is None else {name: array.tolist() for name, array in zip(("weights", "mean", "scale"), model)}


def _unpack_model(model):
    return None if model is None else tuple(np.asarray(model[name], dtype=np.float64) for name in ("weights", "mean", "scale"))


def _configuration(Ps, Ms, train, choice, external_base):
    fitted_members, base = SS.training_members(Ps, Ms, train)
    configuration = {"protocol": PROTOCOL, "kind": choice[0], "choice": choice[1],
                     "base_rule": external_base if base == "independently_frozen" else base,
                     "feature_confidences": list(SS.CONF7), "inner_folds": SS.FOLDS,
                     "implementation_sha256": implementation_identity()}
    if configuration["base_rule"] is None:
        raise ValueError("the independently frozen base rule name is required to export a reusable policy")
    if choice[0] == "stack":
        lam, tau = choice[1]
        d1, d2 = SS.stage_data(Ps, fitted_members, 1), SS.stage_data(Ps, fitted_members, 2)
        configuration.update({"lambda": lam, "threshold": tau,
                              "stage1": _pack_model(SS.fit([d1[i][1:] for i in train], lam)),
                              "stage2": _pack_model(SS.fit([d2[i][1:] for i in train], lam))})
    return configuration, fitted_members


def predict_frozen(configuration, Ps):
    """Apply the exported configuration without reading any problem's gold."""
    if configuration.get("protocol") != PROTOCOL or configuration.get("feature_confidences") != list(SS.CONF7):
        raise ValueError("incompatible frozen policy schema")
    if configuration.get("implementation_sha256") != implementation_identity():
        raise ValueError("frozen policy implementation changed")
    Ms = [SS.members(P, K.BASES[configuration["base_rule"]]) for P in Ps]
    if configuration["kind"] == "member":
        return [M[configuration["choice"]] for M in Ms]
    if configuration["kind"] != "stack":
        raise ValueError("unknown frozen policy kind")
    model1, model2 = _unpack_model(configuration["stage1"]), _unpack_model(configuration["stage2"])
    out = []
    for P, M in zip(Ps, Ms):
        c1, c2 = SS.candidates(M, 1), SS.candidates(M, 2)
        d1 = (c1, SS.features(P, M, 1, c1) if c1 else np.zeros((0, 1)), None)
        d2 = (c2, SS.features(P, M, 2, c2) if c2 else np.zeros((0, 1)), None)
        answer, extra = SS.stacked_answer(model1, model2, configuration["threshold"], d1, d2)
        tokens = M["F0@16"][1] + (sum(t[3] for t in P.ext8) if extra else 0)
        out.append((answer, tokens, extra))
    return out


def _paired(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("paired observations require equal nonempty populations")
    a_only, b_only, p = V.mcnemar(a, b)
    return {"problems": len(a), "a_only_correct": a_only, "b_only_correct": b_only,
            "both_correct": sum(x and y for x, y in zip(a, b)),
            "both_incorrect": sum(not x and not y for x, y in zip(a, b)),
            "accuracy_difference": (sum(a) - sum(b)) / len(a),
            "conditional_exact_mcnemar_p": p,
            "interpretation": "Per-row exploratory statistic conditional on a fixed training-selected policy and IID paired test questions; benchmark reuse prevents fresh-confirmation claims."}


def evaluate_row(Ps, Ms, external_base=None):
    """Fit everything on even IDs; compute held-out outcomes only after freezing.

    Ps/Ms are the existing stack_score.Problem and member-table pairs. The
    exported policy can subsequently be applied by predict_frozen without gold.
    """
    pairs = sorted(zip(Ps, Ms), key=lambda pair: pair[0].index)
    if len(Ps) != len(Ms) or not pairs:
        raise ValueError("nonempty matched problem/member observations required")
    Ps, Ms = map(list, zip(*pairs))
    ids = [(P.bench, P.repo, P.index) for P in Ps]
    E.population_fingerprint(ids)  # rejects duplicate identities
    if len({(P.bench, P.repo) for P in Ps}) != 1:
        raise ValueError("evaluate each model/domain separately")
    train = [i for i, P in enumerate(Ps) if P.index % 2 == 0]
    test = [i for i, P in enumerate(Ps) if P.index % 2 == 1]
    if len(train) < SS.FOLDS or not test:
        raise ValueError("at least five even training questions and one odd test question required")
    floor = [name for name in Ms[0] if not name.startswith("_") and name != "D16"]
    # nested() builds feature/target tables for every supplied row, although it
    # fits only on train. Mask held-out gold at the interface as an additional
    # data-flow barrier; the actual test labels are unavailable until freezing.
    fit_Ps = [copy.copy(P) for P in Ps]
    for i in test:
        fit_Ps[i].ok = lambda candidate: False
    predictions, choice = SS.nested(fit_Ps, Ms, train, test)
    configuration, fitted_members = _configuration(fit_Ps, Ms, train, choice, external_base)
    frozen_floor = max(floor, key=lambda name: (
        sum(Ps[i].ok(fitted_members[i][name][0]) for i in train),
        -sum(fitted_members[i][name][1] for i in train), -floor.index(name)))
    train_ids, test_ids = [ids[i] for i in train], [ids[i] for i in test]
    configuration["training_population_digest"] = E.population_fingerprint(train_ids)
    configuration["frozen_floor_rule"] = frozen_floor
    frozen_digest = fingerprint(configuration)

    # Replay the serialized configuration before using held-out correctness.
    replay = predict_frozen(configuration, [Ps[i] for i in test])
    if replay != [predictions[i] for i in test]:
        raise ValueError("serialized policy does not reproduce the frozen predictions")
    a = [Ps[i].ok(predictions[i][0]) for i in test]
    b = [Ps[i].ok(fitted_members[i][frozen_floor][0]) for i in test]
    observed_best = max(floor, key=lambda name: (
        sum(Ps[i].ok(fitted_members[i][name][0]) for i in test),
        -sum(fitted_members[i][name][1] for i in test), -floor.index(name)))
    c = [Ps[i].ok(fitted_members[i][observed_best][0]) for i in test]
    n = len(test)
    return {
        "protocol": PROTOCOL, "benchmark": Ps[0].bench, "model": Ps[0].repo,
        "designation": "EXPLORATORY_REUSED_BENCHMARK_INTERNAL_HOLDOUT",
        "fresh_external_confirmation": False, "test_labels_used_for_selection": False,
        "split": {"train_ids": train_ids, "test_ids": test_ids,
                  "train_digest": E.population_fingerprint(train_ids), "test_digest": E.population_fingerprint(test_ids),
                  "rule": "even original question indices train; odd original question indices test"},
        "configuration": configuration, "configuration_sha256": frozen_digest,
        "configuration_replay_identical": True,
        "accuracy": {"frozen_decoder": sum(a) / n, "training_selected_floor": sum(b) / n,
                     "observational_test_best_floor": sum(c) / n},
        "correct": {"frozen_decoder": sum(a), "training_selected_floor": sum(b), "observational_test_best_floor": sum(c)},
        "test_problems": n,
        "comparators": {"training_selected_floor": frozen_floor, "observational_test_best_floor": observed_best,
                        "test_best_is_deployable_selection": False},
        "paired_vs_training_selected_floor": _paired(a, b),
        "observed_difference_vs_test_best_floor": (sum(a) - sum(c)) / n,
        "mean_solution_tokens": {"frozen_decoder": sum(predictions[i][1] for i in test) / n,
                                 "training_selected_floor": sum(fitted_members[i][frozen_floor][1] for i in test) / n},
        "total_inference_cost_measured": False,
        "predictions": [{"index": Ps[i].index, "candidate_key": predictions[i][0],
                         "solution_tokens": predictions[i][1], "used_extra_samples": predictions[i][2],
                         "correct": bool(a[k]), "frozen_floor_candidate_key": fitted_members[i][frozen_floor][0],
                         "frozen_floor_correct": bool(b[k])} for k, i in enumerate(test)],
    }


def main(outfile, stackdir, verifydir, freshdir, mathdir=None):
    stacks = SS.load_dir(stackdir, "stack-*.jsonl", lambda r: (r["bench"], r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_17" else None)
    verifiers = SS.load_dir(verifydir, "verify-*.jsonl", lambda r: (r["bench"], r["repo"], r["index"]) if r.get("amendment") == "VALUE_AMEND_16" else None)
    sources = [("gsm8k", E.load_unique(freshdir, "fresh-*.jsonl", lambda r: (r["repo"], r["index"]),
                                      lambda r: r.get("amendment") == "VALUE_AMEND_12"))]
    if mathdir:
        sources.append(("math", E.load_unique(mathdir, "math-*.jsonl", lambda r: (r["repo"], r["index"]),
                                               lambda r: r.get("amendment") == "VALUE_AMEND_15")))
    with open(os.path.join(SS.ROOT, "out", "value", "final", "CERTIFY.json")) as stream:
        external_bases = json.load(stream)["frozen_base"]
    report = {"protocol": PROTOCOL, "rows": {}, "pooled_significance_computed": False,
              "scope": "One frozen even/odd internal holdout per model/domain; all data belong to previously used benchmarks. No fresh external or universal no-regression claim."}
    for bench, rows in sources:
        for repo in sorted({key[0] for key in rows}):
            keys = sorted(key for key in rows if key[0] == repo)
            Ps, Ms = [], []
            base = external_bases[repo] if bench == "gsm8k" else "F0"
            for key in keys:
                identity = (bench, repo, key[1])
                if identity not in stacks or identity not in verifiers:
                    raise ValueError(f"missing stored observation triple: {identity}")
                problem = SS.Problem(bench, repo, key[1], rows[key], verifiers[identity], stacks[identity])
                Ps.append(problem)
                Ms.append(SS.members(problem, K.BASES[base]))
            result = evaluate_row(Ps, Ms, external_base=base)
            result["coverage"] = E.coverage({repo: [key[1] for key in keys]}, {repo: E.expected_indices(bench, repo)})
            report["rows"][f"{bench}:{repo}"] = result
    if not report["rows"]:
        raise ValueError("no stored observation triples to evaluate")
    report["source_sha256"] = {os.path.basename(path): V.sha256_file(path) for path in (__file__, SS.__file__, E.__file__)}
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
    with open(outfile + ".tmp", "w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    os.replace(outfile + ".tmp", outfile)
    print(json.dumps({"output": outfile, "rows": {name: row["accuracy"] for name, row in report["rows"].items()}}))


if __name__ == "__main__":
    main(*sys.argv[1:6])
