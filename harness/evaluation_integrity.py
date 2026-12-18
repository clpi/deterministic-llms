"""Small reusable observation, completeness and empirical policy-frontier checks.

These checks certify finite records and explicitly named metrics. They make no
claim about unseen tasks, mathematical correctness, or total inference cost.
"""
import glob
import hashlib
import json
import math
import os


MODELS = ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base")


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_unique(directory, pattern, key, accept=lambda row: True):
    """Allow exact replay duplicates; reject two different records for one key."""
    out, origins = {}, {}
    for path in sorted(glob.glob(os.path.join(directory, "**", pattern), recursive=True)):
        with open(path) as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not accept(row):
                    continue
                k = key(row)
                if k is None:
                    continue
                if k in out and canonical(out[k]) != canonical(row):
                    raise ValueError(f"conflicting duplicate {k!r}: {origins[k]} and {path}:{line_number}")
                out[k] = row
                origins[k] = f"{path}:{line_number}"
    return out


def expected_indices(bench, repo):
    if bench == "math":
        if repo == MODELS[1]:
            return list(range(500))
        if repo == MODELS[2]:
            return list(range(100))
    if bench == "gsm8k" and repo in MODELS[:2]:
        import numpy as np
        return sorted(int(i) for i in np.random.default_rng(20261127).permutation(1319)[400:800])
    raise ValueError(f"undeclared benchmark/model: {bench}:{repo}")


def coverage(groups, expected):
    """Exact identity coverage, including unknown groups; empty is never complete."""
    rows = {}
    for group in sorted(set(groups) | set(expected)):
        got, want = set(groups.get(group, [])), set(expected.get(group, []))
        rows[group] = {"observed": len(got), "expected": len(want),
                       "missing_ids": sorted(want - got), "unexpected_ids": sorted(got - want)}
    complete = bool(expected) and set(groups) == set(expected) and all(
        r["expected"] > 0 and not r["missing_ids"] and not r["unexpected_ids"] for r in rows.values())
    return {"complete": complete, "groups": rows}


def validate_phase(rows, bench, repo, expected_ids, phase="base", require_provenance=False):
    """Validate one resumable phase without trusting file existence or row count.

    ``phase`` is base, verify, extra (stackgen), or stack (rewards added).
    Partial files return complete=False and can still be retained as evidence.
    Root callers may require_provenance for new GPU artifacts while inspecting
    older records with their explicitly missing fields.
    """
    if phase not in ("base", "verify", "extra", "stack"):
        raise ValueError(f"unknown phase {phase}")
    want = set(expected_ids)
    issues, seen, identities, datasets, reward_identities = [], {}, set(), set(), set()
    for row in rows:
        i = row.get("index")
        if not isinstance(i, int) or isinstance(i, bool):
            issues.append("noninteger index")
            continue
        if i in seen:
            issues.append(f"duplicate index {i}")
        seen[i] = row
        try:
            canonical(row)
        except (TypeError, ValueError):
            issues.append(f"nonfinite or nonserializable observation at {i}")
            continue
        if row.get("repo") != repo or row.get("bench", bench) != bench:
            issues.append(f"wrong row identity at {i}")
        inp = row.get("inputs", {})
        if inp:
            if inp.get("repo", repo) != repo:
                issues.append(f"wrong model provenance at {i}")
            identities.add(canonical({k: inp.get(k) for k in ("repo", "commit", "dtype", "device", "batched")}))
        if require_provenance and (not inp.get("commit") or not inp.get("dtype")):
            issues.append(f"missing model provenance at {i}")
        if row.get("data_sha256"):
            datasets.add(row["data_sha256"])
        elif require_provenance and phase == "base":
            issues.append(f"missing dataset identity at {i}")
        try:
            if phase == "base":
                for side in ("cot", "pal"):
                    for suffix, n in (("-greedy", 1), ("-8", 8)):
                        name = side + suffix
                        method = row["methods"][name]
                        if any(len(x) != n for x in (method["paths"], method["answers"], row["conf"][name])):
                            raise ValueError(f"wrong path count {name}")
            elif phase == "verify":
                if len(row["checkers"]) != 8 or len(row["csv"]) != 8:
                    raise ValueError("wrong checker/CSV count")
                for checker in row["checkers"]:
                    if len(checker["results"]) != len(row["clusters"]) or len(checker["shuffled"]) != len(row["next_clusters"]):
                        raise ValueError("wrong checker result count")
            else:
                if any(len(x) != 8 for x in (row["extra"]["paths"], row["extra"]["answers"], row["conf_extra"])):
                    raise ValueError("wrong extra sample count")
                if phase == "extra" and len(row["texts16"]) != 16:
                    raise ValueError("wrong reward input count")
                if phase == "stack":
                    if len(row["prm16"]) != 16 or len(row["prm16_steps"]) != 16:
                        raise ValueError("wrong reward output count")
                    for score, steps in zip(row["prm16"], row["prm16_steps"]):
                        finite_score = lambda x: type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1
                        if not isinstance(steps, list) or not all(finite_score(s) for s in steps):
                            raise ValueError("invalid reward steps")
                        if (not steps and score is not None) or (steps and (
                                not finite_score(score) or not math.isclose(score, sum(steps) / len(steps),
                                                                            rel_tol=1e-12, abs_tol=1e-12))):
                            raise ValueError("reward mean does not match its steps")
                    reward = row.get("prm_inputs", {})
                    if not isinstance(reward, dict):
                        raise ValueError("invalid reward provenance")
                    if require_provenance and any(not reward.get(k) for k in (
                            "repo", "commit", "dtype", "device", "weights_sha256")):
                        raise ValueError("missing reward provenance")
                    if reward:
                        reward_identities.add(canonical({k: reward.get(k) for k in (
                            "repo", "commit", "dtype", "device", "weights_sha256", "batched")}))
                    lengths = row.get("prm16_input_tokens")
                    if lengths is not None or require_provenance:
                        if not isinstance(lengths, list) or len(lengths) != 16 or any(type(n) is not int or n < 0 for n in lengths):
                            raise ValueError("invalid reward input token counts")
                    source = row.get("reward_source_sha256")
                    if require_provenance and (not isinstance(source, str) or len(source) != 64 or
                                               any(c not in "0123456789abcdef" for c in source)):
                        raise ValueError("missing reward source identity")
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"invalid {phase} row {i}: {exc}")
    if len(identities) > 1:
        issues.append("mixed model execution identities")
    if len(datasets) > 1:
        issues.append("mixed dataset identities")
    if len(reward_identities) > 1:
        issues.append("mixed reward execution identities")
    missing, extra = sorted(want - set(seen)), sorted(set(seen) - want)
    return {"complete": bool(want) and not missing and not extra and not issues,
            "rows": len(rows), "missing_ids": missing, "unexpected_ids": extra,
            "issues": issues, "model_identities": sorted(identities), "dataset_identities": sorted(datasets)}


def require_compatible_provenance(*rows):
    """Reject conflicting recorded identities; missing old fields are not invented."""
    for field in ("repo", "commit", "dtype", "device", "batched"):
        values = [row.get("inputs", {}).get(field) for row in rows]
        values = {canonical(v) for v in values if v is not None}
        if len(values) > 1:
            raise ValueError(f"incompatible phase provenance for {field}: {sorted(values)}")
    data = {row["data_sha256"] for row in rows if row.get("data_sha256")}
    if len(data) > 1:
        raise ValueError("incompatible phase dataset identity")


def population_fingerprint(ids):
    """Order-independent digest of distinct, explicit observation identities."""
    encoded = [canonical(i) for i in ids]
    if len(set(encoded)) != len(encoded):
        raise ValueError("duplicate population identity")
    return hashlib.sha256(canonical(sorted(encoded)).encode()).hexdigest()


def _population_identity(policies, population_ids, population_digest):
    def declared(ids, digest):
        if digest is not None and (not isinstance(digest, str) or len(digest) != 64 or
                                   any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("population_digest must be a lowercase SHA256 digest")
        if ids is not None:
            if len(ids) != next(iter(policies.values()))["problems"]:
                raise ValueError("population identities do not match the observation count")
            got = population_fingerprint(ids)
            if digest is not None and digest != got:
                raise ValueError("population IDs and digest disagree")
            return got
        return digest

    shared = declared(population_ids, population_digest)
    individual = [declared(p.get("population_ids"), p.get("population_digest")) for p in policies.values()]
    if shared is None and any(x is not None for x in individual) and any(x is None for x in individual):
        raise ValueError("mixed population identity declarations")
    digests = {x for x in individual + [shared] if x is not None}
    if len(digests) > 1:
        raise ValueError("policies describe different evaluation populations")
    return next(iter(digests)) if digests else None


def empirical_frontier(policies, population_ids=None, population_digest=None):
    """Exact finite accuracy/cost frontier and domination witnesses.

    Policy records contain correct, problems and cost. Cost is one consistently
    measured unit chosen by the caller. Equal metric pairs stay on the frontier.
    Supply shared population_ids/population_digest, or declare them in every
    policy record, to establish identity in addition to equal counts. Omitting
    identities is supported for legacy diagnostics and explicitly marked unchecked.
    """
    if not policies:
        return {"frontier": [], "dominated_by": {}, "population_digest": None, "population_identity_checked": False}
    sizes = {p["problems"] for p in policies.values()}
    if len(sizes) != 1 or next(iter(sizes)) <= 0:
        raise ValueError("policies require the same nonempty evaluation population")
    for p in policies.values():
        if not 0 <= p["correct"] <= p["problems"] or not math.isfinite(p["cost"]) or p["cost"] < 0:
            raise ValueError("invalid policy observation")
    identity = _population_identity(policies, population_ids, population_digest)
    frontier, dominated = [], {}
    for name, p in sorted(policies.items()):
        better = [n for n, q in sorted(policies.items()) if
                  q["correct"] >= p["correct"] and q["cost"] <= p["cost"] and
                  (q["correct"] > p["correct"] or q["cost"] < p["cost"])]
        if better:
            dominated[name] = better[0]
        else:
            frontier.append(name)
    return {"frontier": frontier, "dominated_by": dominated,
            "population_digest": identity, "population_identity_checked": identity is not None}


def choose_under_budget(calibration_policies, max_mean_cost, population_ids=None, population_digest=None):
    """Choose using supplied calibration observations only; never reads test data."""
    empirical_frontier(calibration_policies, population_ids, population_digest)
    if not math.isfinite(max_mean_cost) or max_mean_cost < 0:
        raise ValueError("invalid budget")
    feasible = [n for n, p in calibration_policies.items() if p["cost"] / p["problems"] <= max_mean_cost]
    if not feasible:
        return None
    return min(feasible, key=lambda n: (-calibration_policies[n]["correct"], calibration_policies[n]["cost"], n))
