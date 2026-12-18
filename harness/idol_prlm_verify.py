"""Independent checks for the bounded Idol/Qwen inference experiment.

This module does not import the generation driver, native scorer, or its NumPy
oracle. Retained full integer vectors can be replayed independently. Hash-only
steps establish trace integrity and recorded online agreement, not independent
re-execution of the model or of an unavailable vector.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
from datetime import datetime
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct


ROW_SCHEMA = "prlm.idol-hf.row.v1"
METHODS = ("greedy", "sample", "prlm_zero", "prlm_axes")
PRLM_METHODS = ("prlm_zero", "prlm_axes")
SELECTION_FIELDS = {"token", "score", "runner_up_token", "runner_up_score", "margin", "unique", "visited"}
I64_MIN, I64_MAX = -(2 ** 63), 2 ** 63 - 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def integer(value, *, minimum=None, maximum=None):
    return (type(value) is int and (minimum is None or value >= minimum)
            and (maximum is None or value <= maximum))


def digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _json(data):
    def nonfinite(value):
        raise ValueError("nonfinite JSON value: " + value)
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=nonfinite)


def artifact(root, name):
    """Accept only regular files reached without symlinks inside this bundle."""
    require(type(name) is str and bool(name), "artifact path required")
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts, "artifact escapes bundle")
    path = Path(root)
    for part in relative.parts:
        path = path / part
        require(not path.is_symlink(), "symlink artifact refused")
    require(path.is_file(), "missing artifact: " + name)
    return path


def json_lines(path):
    rows = []
    with Path(path).open("rb") as stream:
        for number, line in enumerate(stream, 1):
            require(len(line) <= 8 * 1024 * 1024, "oversize JSON line")
            if line.strip():
                value = _json(line)
                require(type(value) is dict, "JSON line must be an object at " + str(number))
                rows.append(value)
    return rows


def token_bytes(tokens):
    require(type(tokens) is list and all(integer(t, minimum=0, maximum=2 ** 31 - 1) for t in tokens),
            "token IDs must be signed-i32 representable nonnegative integers")
    return b"".join(struct.pack("<i", token) for token in tokens)


def parse_answer(text, benchmark):
    """Reimplement the frozen text extraction rule without worker imports.

    Parsing is separate from correctness. In particular, an arbitrary final
    number can be a well-formed but incorrect GSM answer, and MATH equivalence
    still needs a post-generation symbolic grader.
    """
    require(type(text) is str and benchmark in ("gsm8k", "math"), "answer text and benchmark required")
    if benchmark == "gsm8k":
        cuts = [text.find(stop) for stop in ("\nQ:", "\n\n") if stop in text]
        body = text[:min(cuts)] if cuts else text
        def numeric(value):
            try:
                result = float(value.replace(",", "").replace("$", "").rstrip("."))
            except ValueError:
                return None
            return result
        explicit = re.findall(r"The answer is (-?[0-9.,]+)", body)
        if explicit:
            result = numeric(explicit[-1])
        else:
            values = [numeric(value) for value in re.findall(r"-?[0-9][0-9,]*\.?[0-9]*", body)]
            valid = [value for value in values if value is not None]
            result = valid[-1] if valid else None
        return result if result is not None and math.isfinite(result) else None
    body = text.split("\n\nProblem:", 1)[0]
    start = body.rfind("\\boxed{")
    if start < 0:
        return None
    first, depth = start + len("\\boxed{"), 1
    for at in range(first, len(body)):
        if body[at] == "{": depth += 1
        elif body[at] == "}":
            depth -= 1
            if depth == 0:
                return body[first:at].strip()
    return None


def _answer(row):
    if row["status"] == "error":
        require(row["answer"] is None, "failed observation has an answer")
        return None
    expected = parse_answer(row["text"], row["benchmark"])
    require(type(row["answer"]) is type(expected) and row["answer"] == expected,
            "declared answer differs from independently parsed output text")
    require(row["status"] == ("ok" if expected is not None else "invalid"),
            "answer validity differs from independently parsed output text")
    return expected


def score_selection(base, prefix, weights, *, repetition_window=64):
    """Full-vocabulary exact integer oracle; stable token-ID tie breaking."""
    require(type(base) is list and len(base) >= 2
            and all(integer(value, minimum=-(2 ** 31), maximum=2 ** 31 - 1) for value in base),
            "at least two signed-i32 base scores required")
    token_bytes(prefix)
    require(type(weights) is list and len(weights) == 2
            and all(integer(value, minimum=-(2 ** 31), maximum=2 ** 31 - 1) for value in weights),
            "two signed-i32 named-axis weights required")
    require(integer(repetition_window, minimum=1), "positive repetition window required")
    require(all(token < len(base) for token in prefix), "prefix token outside vocabulary")
    repeated = Counter(prefix[-repetition_window:])
    follows = set()
    if len(prefix) >= 3:
        pair = prefix[-2:]
        follows = {prefix[i + 2] for i in range(len(prefix) - 2) if prefix[i:i + 2] == pair}
    first, second = None, None
    for token, raw in enumerate(base):
        score = raw - weights[0] * repeated[token] - weights[1] * (token in follows)
        require(I64_MIN <= score <= I64_MAX, "native i64 score overflow")
        candidate = (score, -token)
        if first is None or candidate > first:
            second, first = first, candidate
        elif second is None or candidate > second:
            second = candidate
    margin = first[0] - second[0]
    require(margin <= I64_MAX, "native i64 margin overflow")
    return {"token": -first[1], "score": first[0], "runner_up_token": -second[1],
            "runner_up_score": second[0], "margin": margin, "unique": margin > 0,
            "visited": len(base)}


def _selection(record, output_token):
    require(type(record) is dict and set(record) == SELECTION_FIELDS, "exact native selection fields required")
    require(integer(record["visited"], minimum=2), "full vocabulary visit count required")
    for field in ("token", "runner_up_token"):
        require(integer(record[field], minimum=0, maximum=record["visited"] - 1), "selection token outside vocabulary")
    require(record["token"] == output_token and record["token"] != record["runner_up_token"],
            "native selection does not match generated token or runner-up")
    for field in ("score", "runner_up_score"):
        require(integer(record[field], minimum=I64_MIN, maximum=I64_MAX), "selection score outside i64")
    require(integer(record["margin"], minimum=0, maximum=I64_MAX)
            and record["margin"] == record["score"] - record["runner_up_score"], "incorrect native margin")
    require(type(record["unique"]) is bool and record["unique"] == (record["margin"] > 0), "incorrect uniqueness claim")
    require(record["margin"] > 0 or record["token"] < record["runner_up_token"], "noncanonical native tie")


def _resources(resources):
    require(type(resources) is dict and bool(resources), "resource totals required")
    for name, value in resources.items():
        require(type(name) is str and name and type(value) is dict
                and set(value) == {"capacity", "spent", "held", "available"}, "exact resource accounting fields required")
        require(all(integer(value[k], minimum=0) for k in value), "negative or noninteger resource accounting")
        require(value["available"] == value["capacity"] - value["spent"] - value["held"],
                "resource conservation failed")


def _journal(row):
    record = row["journal"]
    fields = {"path", "attempt", "action_key", "fence", "evidence_id", "settlement", "resources_before", "resources_after"}
    require(type(record) is dict and fields <= set(record), "Journal execution binding required")
    require(all(type(record[k]) is str and record[k] for k in ("path", "attempt", "action_key")),
            "named Journal execution identities required")
    require(integer(record["fence"], minimum=1), "positive claim fence required")
    before, after, settlement = record["resources_before"], record["resources_after"], record["settlement"]
    _resources(before); _resources(after)
    require(set(before) == set(after), "resource inventory changed during settlement")
    require(all(before[name]["capacity"] == after[name]["capacity"] for name in before), "resource capacity changed during settlement")
    require(type(settlement) is dict and settlement.get("attempt") == record["attempt"], "settlement belongs to another attempt")
    cost = settlement.get("new_consumed_cost")
    require(integer(cost, minimum=len(row["output_ids"]), maximum=row["invocation"]["max_new"]), "known output charge must cover observed tokens within the ceiling")
    if row["status"] != "error":
        require(cost == len(row["output_ids"]), "new token charge differs from actual output tokens")
        require(settlement.get("status") == "completed" and settlement.get("admitted") is True
                and settlement.get("current_eligible") is True, "completed current evidence settlement required")
    else:
        require(settlement.get("status") in ("completed", "failed"), "failed work must have a known settlement")
    require(settlement.get("liability_retained") is False, "unresolved execution liability remains")
    require((type(record["evidence_id"]) is str and bool(record["evidence_id"]))
            or (record["evidence_id"] is None and settlement.get("admitted") is False), "admitted evidence identity required")
    changed = [name for name in before if after[name]["spent"] - before[name]["spent"] == cost
               and before[name]["held"] - after[name]["held"] == row["invocation"]["max_new"]]
    require(len(changed) == 1, "settlement must release one output ceiling and charge exactly its output tokens")
    for name in before:
        if name != changed[0]:
            require(before[name] == after[name], "unrelated resource changed in recorded settlement")
    return {"resource": changed[0], "charged": cost,
            "attempt": (record["path"], record["attempt"]), "evidence": record["evidence_id"]}


def verify_row(root, row):
    required = {"schema", "run_id", "question_id", "benchmark", "index", "split", "model_key", "method",
                "invocation", "prompt", "input_ids", "output_ids", "text", "answer", "status", "stop_reason",
                "metrics", "native", "journal"}
    require(type(row) is dict and required <= set(row) and row["schema"] == ROW_SCHEMA, "incompatible inference row")
    require(all(type(row[k]) is str and row[k] for k in ("run_id", "question_id", "model_key")), "stable run identities required")
    require(row["benchmark"] in ("gsm8k", "math") and integer(row["index"], minimum=0)
            and row["question_id"] == row["benchmark"] + ":" + str(row["index"]), "question identity mismatch")
    require(row["split"] in ("dev", "eval", "reused", "smoke") and row["method"] in METHODS, "undeclared split or method")
    require(row["benchmark"] != "math" or row["split"] == "reused", "previously used MATH questions cannot be relabeled fresh")
    require(type(row["prompt"]) is str and row["prompt"] and type(row["text"]) is str, "prompt/output text required")
    token_bytes(row["input_ids"]); token_bytes(row["output_ids"])
    require(bool(row["input_ids"]), "empty model input")
    invocation = row["invocation"]
    fields = {"seed", "weights", "max_new", "stops", "scale", "repetition_window"}
    require(type(invocation) is dict and fields <= set(invocation), "generation invocation fields required")
    require(invocation["scale"] == 256 and type(invocation["scale"]) is int
            and invocation["repetition_window"] == 64, "quantization or repetition contract changed")
    require(integer(invocation["max_new"], minimum=1) and len(row["output_ids"]) <= invocation["max_new"], "output ceiling exceeded")
    require(type(invocation["stops"]) is list and all(type(s) is str and s for s in invocation["stops"]), "finite stop strings required")
    require(type(invocation["weights"]) is list and len(invocation["weights"]) == 2
            and all(integer(w, minimum=-(2 ** 31), maximum=2 ** 31 - 1) for w in invocation["weights"]), "invalid named-axis weights")
    if row["method"] == "sample":
        require(integer(invocation["seed"], minimum=0), "sampling needs an explicit seed")
    else:
        require(invocation["seed"] is None, "deterministic methods must not acquire sampled identity")
    if row["method"] != "prlm_axes":
        require(invocation["weights"] == [0, 0], "baseline or null method has nonzero axes")
    else:
        require(invocation["weights"] != [0, 0], "named-axis condition is a null ablation")
    require(row["status"] in ("ok", "invalid", "error"), "unknown observation status")
    require(row["stop_reason"] in ("eos", "stop", "max_new", "error"), "unknown stopping reason")
    require((row["status"] == "error") == (row["stop_reason"] == "error"), "error status and stopping reason disagree")
    if row["stop_reason"] == "max_new":
        require(len(row["output_ids"]) == invocation["max_new"], "max_new stop before the ceiling")
    if row["status"] != "ok":
        require(row["answer"] is None, "invalid or failed observation has an answer")
    _answer(row)
    metrics = row["metrics"]
    require(type(metrics) is dict and {"generation_seconds", "native_seconds", "reference_seconds", "model_forward_passes"} <= set(metrics),
            "generation work counters required")
    for name in ("generation_seconds", "native_seconds", "reference_seconds"):
        require(type(metrics[name]) in (int, float) and math.isfinite(metrics[name]) and metrics[name] >= 0, "invalid elapsed time")
    require(integer(metrics["model_forward_passes"], minimum=0), "invalid model forward count")
    accounting = _journal(row)
    result = {"run_id": row["run_id"], "steps": 0, "raw_replayed_steps": [], "accounting": accounting}
    if row["method"] not in PRLM_METHODS or (row["status"] == "error" and row["native"] is None):
        require(row["native"] is None, "baseline must not claim native selection")
        return result
    native = row["native"]
    require(type(native) is dict and {"steps", "mismatches", "audit_steps", "trace_sha256"} <= set(native), "native trace binding required")
    require(integer(native["steps"], minimum=0) and native["steps"] == len(row["output_ids"]), "native step count differs from output")
    require(type(native["mismatches"]) is int and native["mismatches"] == 0, "native/reference disagreement")
    require(type(native["audit_steps"]) is list
            and all(integer(step, minimum=0, maximum=native["steps"] - 1) for step in native["audit_steps"])
            and native["audit_steps"] == sorted(set(native["audit_steps"]))
            and digest(native["trace_sha256"]), "invalid native audit declaration")
    name = native.get("trace_path", "traces/" + sha(row["run_id"].encode()) + ".jsonl")
    path = artifact(root, name)
    require(sha(path.read_bytes()) == native["trace_sha256"], "native trace digest mismatch")
    trace = json_lines(path)
    require(len(trace) == native["steps"], "trace does not cover every generated token")
    prefix, vocabulary = list(row["input_ids"]), None
    for step, item in enumerate(trace):
        require({"step", "prefix_sha256", "base_sha256", "selection", "weights", "oracle_equal"} <= set(item), "incomplete token trace")
        require(type(item["step"]) is int and item["step"] == step, "token trace is reordered or duplicated")
        require(item["prefix_sha256"] == sha(token_bytes(prefix)), "token trace binds another prefix")
        require(digest(item["base_sha256"]), "quantized logit identity required")
        require(item["weights"] == invocation["weights"] and item["oracle_equal"] is True, "axis change or online selector mismatch")
        _selection(item["selection"], row["output_ids"][step])
        size = item["selection"]["visited"]
        require(vocabulary is None or size == vocabulary, "vocabulary changed within a run")
        vocabulary = size
        require(all(token < size for token in prefix), "prefix token exceeds traced vocabulary")
        if item.get("raw_base_path") is not None:
            raw_path = artifact(root, item["raw_base_path"])
            require(raw_path.suffix == ".gz", "raw score vector must be gzip-compressed i32")
            with gzip.open(raw_path, "rb") as stream:
                raw = stream.read(size * 4 + 1)
            require(len(raw) == size * 4 and sha(raw) == item["base_sha256"], "raw vector shape or digest mismatch")
            base = [value[0] for value in struct.iter_unpack("<i", raw)]
            expected = score_selection(base, prefix, invocation["weights"], repetition_window=64)
            require(item["selection"] == expected, "native result differs from independent full-vocabulary replay")
            result["raw_replayed_steps"].append(step)
        prefix.append(row["output_ids"][step])
    require(native["audit_steps"] == result["raw_replayed_steps"], "declared raw audit steps differ")
    result["steps"] = len(trace)
    return result


def _contract_inventory(root, rows, questions, contract):
    """Bind completeness and decoder conditions to the retained declaration."""
    require(type(contract) is dict and contract.get("schema") == "prlm.idol-hf.contract.v1",
            "incompatible experiment contract")
    run = _json(artifact(root, "RUN.json").read_bytes())
    require(run.get("schema") == "prlm.idol-hf.run.v1" and run.get("phase") in ("smoke", "main")
            and run.get("completed") is True and run.get("controls_completed") is True,
            "retained campaign did not report complete execution")
    phase = run["phase"]
    population = contract["smoke"]["questions"] if phase == "smoke" else contract["questions"]
    expected_questions = {benchmark + ":" + str(index): (benchmark, index, split)
                          for benchmark, splits in population.items() for split, indices in splits.items() for index in indices}
    require(len(expected_questions) == len(questions)
            and {q["question_id"]: (q["benchmark"], q["index"], q["split"]) for q in questions} == expected_questions,
            "question inventory differs from frozen experiment contract")
    for question in questions:
        require(question.get("dataset_sha256") == contract["datasets"][question["benchmark"]]["sha256"],
                "question dataset identity differs from frozen contract")
    require(set(contract["methods"]) == set(METHODS) and bool(contract["models"]), "contract comparator inventory differs")
    expected = {(qid, model, method) for qid in expected_questions for model in contract["models"] for method in METHODS}
    require(run.get("completed_runs") == len(rows) and run.get("expected_runs") == len(expected),
            "reported population counters differ from frozen inventory")
    audited = set()
    for row in rows:
        spec = row["invocation"]
        benchmark = contract["generation"][row["benchmark"]]
        ceiling = contract["smoke"]["max_new"] if phase == "smoke" else benchmark["max_new"]
        seed = int(sha((row["question_id"] + ":" + row["model_key"] + ":sample").encode())[:12], 16) if row["method"] == "sample" else None
        require(spec["max_new"] == ceiling and spec["stops"] == benchmark["stops"]
                and spec["weights"] == contract["methods"][row["method"]]["weights"]
                and spec.get("temperature") == 0.7 and spec["seed"] == seed,
                "recorded decoder conditions differ from frozen contract")
        if row["method"] in PRLM_METHODS and (phase == "smoke" or row["question_id"] in contract["audit"]["question_ids"]):
            audited.update((row["run_id"], step) for step in contract["audit"]["steps"] if step < len(row["output_ids"]))
    require({tuple(item) for item in run.get("required_audits", [])} == audited,
            "reported raw audit inventory differs from frozen contract")
    return expected, audited


def verify(directory, *, questions=None, expected_runs=None, required_audits=None, contract=None):
    """Verify retained evidence; caller supplies the frozen campaign inventory."""
    root = Path(directory)
    rows = json_lines(artifact(root, "records.jsonl"))
    require(bool(rows), "empty inference collection")
    if questions is None:
        questions = json_lines(artifact(root, "QUESTIONS.jsonl"))
    require(type(questions) is list and bool(questions), "declared question inventory required")
    by_question = {}
    for question in questions:
        require(type(question) is dict and {"question_id", "benchmark", "index", "split"} <= set(question), "invalid question inventory")
        identity = question["question_id"]
        require(identity not in by_question, "duplicate question inventory identity")
        by_question[identity] = question
    if contract is None and (root / "CONTRACT.json").exists():
        contract = _json(artifact(root, "CONTRACT.json").read_bytes())
    frozen_expected, frozen_audits = None, set()
    if contract is not None:
        frozen_expected, frozen_audits = _contract_inventory(root, rows, questions, contract)
    run_ids, triples, attempts, evidence = set(), set(), set(), set()
    references, audited, checks = {}, set(), []
    for row in rows:
        checked = verify_row(root, row)
        require(row["run_id"] not in run_ids, "duplicate run identity")
        run_ids.add(row["run_id"])
        triple = (row["question_id"], row["model_key"], row["method"])
        require(triple not in triples, "duplicate question/model/method run")
        triples.add(triple)
        require(row["question_id"] in by_question, "run is outside declared questions")
        question = by_question[row["question_id"]]
        require(all(row[name] == question[name] for name in ("benchmark", "index", "split")), "question metadata changed")
        pair = (row["question_id"], row["model_key"])
        reference = {key: row[key] for key in ("prompt", "input_ids")}
        reference.update({key: row["invocation"][key] for key in ("max_new", "stops", "scale", "repetition_window")})
        require(pair not in references or references[pair] == reference, "comparators use different prompts, inputs, or ceilings")
        references[pair] = reference
        account = checked["accounting"]
        require(account["attempt"] not in attempts and (account["evidence"] is None or account["evidence"] not in evidence),
                "realized observation or execution attempt reused as another paid run")
        attempts.add(account["attempt"])
        if account["evidence"] is not None:
            evidence.add(account["evidence"])
        audited.update((row["run_id"], step) for step in checked["raw_replayed_steps"])
        checks.append(checked)
    expected = {tuple(item) for item in expected_runs} if expected_runs is not None else {
        (identity, model, method) for identity in by_question for model in {r["model_key"] for r in rows} for method in METHODS}
    require(triples == expected, "missing or undeclared question/model/method coverage")
    require(frozen_expected is None or triples == frozen_expected, "missing or undeclared frozen contract coverage")
    if required_audits is None:
        first = [q["question_id"] for q in questions if q["benchmark"] == "gsm8k" and q["split"] == "dev"][:2]
        required_audits = {(r["run_id"], step) for r in rows if r["question_id"] in first and r["method"] in PRLM_METHODS
                           for step in range(min(2, len(r["output_ids"])))}
    require(({tuple(item) for item in required_audits} | frozen_audits) <= audited, "predeclared raw audit steps are missing")
    require(bool(audited), "at least one independently replayed raw model vector required")
    steps = sum(c["steps"] for c in checks)
    return {"schema": "prlm.idol-hf-verification.v1", "verified": True, "runs": len(rows),
            "questions": len(by_question), "methods": list(METHODS), "models": sorted({r["model_key"] for r in rows}),
            "native_steps": steps, "online_agreement_recorded_steps": steps,
            "independently_replayed_raw_steps": len(audited), "hash_only_steps": steps - len(audited),
            "all_native_steps_independently_replayed": len(audited) == steps,
            "new_generated_tokens": sum(c["accounting"]["charged"] for c in checks),
            "records_sha256": sha(artifact(root, "records.jsonl").read_bytes()),
            "frozen_contract_inventory_checked": contract is not None,
            "scope": "Exact integer selector replay for retained raw vectors; trace and reported execution-accounting consistency for all rows.",
            "model_logits_independently_recomputed": False, "journal_database_independently_audited": False,
            "external_execution_authenticated": False, "sequence_optimality_established": False,
            "lean_refinement_established": False}


def _binomial_cdf(n, k, probability):
    if k < 0: return 0.0
    if k >= n or probability == 0: return 1.0
    if probability == 1: return 0.0
    logp, logq = math.log(probability), math.log1p(-probability)
    return min(1.0, math.fsum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                    + i * logp + (n - i) * logq) for i in range(k + 1)))


def _binomial_interval(successes, n, alpha=0.025):
    """Equal-tail exact binomial limits, with numeric inversion of the tails."""
    def invert(k, target):
        low, high = 0.0, 1.0
        for _ in range(65):
            mid = (low + high) / 2
            if _binomial_cdf(n, k, mid) > target: low = mid
            else: high = mid
        return (low + high) / 2
    return (0.0 if successes == 0 else invert(successes - 1, 1 - alpha / 2),
            1.0 if successes == n else invert(successes, alpha / 2))


def paired(first, second):
    require(type(first) is list and type(second) is list and len(first) == len(second) and bool(first)
            and all(type(v) is bool for v in first + second), "matched nonempty Boolean outcomes required")
    n = len(first)
    wins = sum(a and not b for a, b in zip(first, second))
    losses = sum(b and not a for a, b in zip(first, second))
    discordant = wins + losses
    p = 1.0 if discordant == 0 else min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2 ** discordant)
    win_bounds, loss_bounds = _binomial_interval(wins, n), _binomial_interval(losses, n)
    return {"questions": n, "first_only_correct": wins, "second_only_correct": losses,
            "both_correct": sum(a and b for a, b in zip(first, second)),
            "neither_correct": sum(not a and not b for a, b in zip(first, second)),
            "accuracy_difference": (wins - losses) / n, "exact_conditional_mcnemar_p": p,
            "conservative_95pct_paired_difference_interval": [win_bounds[0] - loss_bounds[1], win_bounds[1] - loss_bounds[0]],
            "interval_method": "Difference of two 97.5% Clopper-Pearson discordance intervals; Bonferroni coverage under IID paired questions."}


def analyze(rows, judgments):
    """Post-generation reporting only; correctness never enters token selection."""
    require(len({row["run_id"] for row in rows}) == len(rows)
            and len({(row["question_id"], row["model_key"], row["method"]) for row in rows}) == len(rows),
            "duplicate analysis observation")
    require(type(judgments) is dict and set(judgments) == {r["run_id"] for r in rows}
            and all(type(value) is bool for value in judgments.values()), "one post-generation judgment per run required")
    require(all(row["status"] == "ok" or not judgments[row["run_id"]] for row in rows), "invalid or failed answers cannot be scored correct")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["benchmark"], row["split"], row["model_key"])].append(row)
    result = {}
    for identity, members in sorted(groups.items()):
        by_method = {method: {row["question_id"]: row for row in members if row["method"] == method} for method in METHODS}
        inventories = [set(values) for values in by_method.values()]
        require(bool(inventories[0]) and all(values == inventories[0] for values in inventories), "incomplete paired analysis inventory")
        ids = sorted(inventories[0])
        outcomes, methods = {}, {}
        for method, values in by_method.items():
            ordered = [values[name] for name in ids]
            correct = [judgments[row["run_id"]] for row in ordered]
            outcomes[method] = correct
            methods[method] = {"questions": len(ids), "correct": sum(correct), "accuracy": sum(correct) / len(ids),
                               "invalid_answers": sum(row["status"] != "ok" or row["answer"] is None for row in ordered),
                               "truncated": sum(row["stop_reason"] == "max_new" for row in ordered),
                               "generated_tokens": sum(len(row["output_ids"]) for row in ordered),
                               "mean_generation_seconds": math.fsum(row["metrics"]["generation_seconds"] for row in ordered) / len(ids),
                               "native_seconds": math.fsum(row["metrics"]["native_seconds"] for row in ordered),
                               "reference_seconds": math.fsum(row["metrics"]["reference_seconds"] for row in ordered)}
        result[":".join(identity)] = {"question_ids": ids, "methods": methods,
            "paired": {"prlm_axes_vs_" + other: paired(outcomes["prlm_axes"], outcomes[other])
                       for other in ("greedy", "sample", "prlm_zero")},
            "null_vs_float_greedy_identical_outputs": sum(by_method["prlm_zero"][q]["output_ids"] == by_method["greedy"][q]["output_ids"] for q in ids),
            "interpretation": {"eval": "Fresh-question evaluation", "dev": "DEV descriptive",
                               "smoke": "Execution qualification only; no quality estimate"}.get(identity[1],
                               "Previously used questions; new outputs only")}
    return {"schema": "prlm.idol-hf-analysis.v1", "groups": result, "test_selected_policy": False,
            "pooled_model_significance": False, "cost_scope": "Generated tokens and reported path/batch latency; not GPU bills or total compute.",
            "global_or_sequence_optimality_established": False}


def exact_number(value):
    """Parse a complete numeric answer independently; no fuzzy gold matching."""
    if type(value) is int:
        return Fraction(value)
    if type(value) is float:
        return Fraction(str(value)) if math.isfinite(value) else None
    if type(value) is not str:
        return None
    text = value.strip()
    if "####" in text:
        text = text.rsplit("####", 1)[1].strip()
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    text = text.replace(",", "")
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/[+-]?\d+)?", text):
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def gsm_judgments(rows, questions):
    """Grade declared GSM answers after generation; symbolic MATH is separate."""
    by_id = {question["question_id"]: question for question in questions}
    require(len(by_id) == len(questions), "duplicate grading question identity")
    result = {}
    for row in rows:
        if row["benchmark"] != "gsm8k":
            continue
        require(row["question_id"] in by_id, "answer refers to an undeclared question")
        _answer(row)
        gold = exact_number(by_id[row["question_id"]].get("gold"))
        require(gold is not None, "GSM gold is not an exact numeric answer")
        answer = exact_number(row["answer"])
        require(row["run_id"] not in result, "duplicate grading run")
        result[row["run_id"]] = row["status"] == "ok" and answer is not None and answer == gold
    return result


def audit_policy(rows, questions, policy, *, run=None):
    """Recompute finite DEV choice independently of the retained optimizer.

    Existing policy-certificate validation is an additional integrity check.
    Expected option metrics and the canonical optimum below come directly from
    completed DEV answers and measured costs, never from that certificate.
    """
    fields = {"schema", "dev_question_ids", "options", "selected_option_id", "ordering", "revision",
              "domain", "query", "source_rows_sha256", "frozen_before_eval", "frozen_at"}
    require(type(policy) is dict and fields <= set(policy)
            and policy["schema"] == "prlm.idol-hf.policy.v1", "incompatible frozen policy")
    require(policy["ordering"] == ["errors", "generated_tokens"] and policy["frozen_before_eval"] is True,
            "policy objective or pre-evaluation freeze changed")
    dev_ids = sorted(q["question_id"] for q in questions if q["benchmark"] == "gsm8k" and q["split"] == "dev")
    require(bool(dev_ids) and len(set(dev_ids)) == len(dev_ids) and policy["dev_question_ids"] == dev_ids,
            "policy uses a different DEV population")
    dev = [row for row in rows if row["benchmark"] == "gsm8k" and row["split"] == "dev"]
    require(policy["source_rows_sha256"] == sha(canonical(dev).encode()), "frozen policy source rows differ")
    judgments = gsm_judgments(dev, questions)
    models = sorted({row["model_key"] for row in rows})
    expected, identities = {}, set()
    for model in models:
        for method in METHODS:
            option_id = model + ":" + method
            subset = [row for row in dev if row["model_key"] == model and row["method"] == method]
            require(len(subset) == len(dev_ids) and {r["question_id"] for r in subset} == set(dev_ids),
                    "incomplete or duplicated DEV option population")
            for row in subset:
                require(row["run_id"] not in identities, "duplicate DEV run identity")
                identities.add(row["run_id"])
            expected[option_id] = {"option_id": option_id, "model_key": model, "method": method,
                "errors": sum(not judgments[row["run_id"]] for row in subset),
                "generated_tokens": sum(len(row["output_ids"]) for row in subset)}
    require(type(policy["options"]) is list and len(policy["options"]) == len(expected)
            and len({o.get("option_id") for o in policy["options"] if type(o) is dict}) == len(expected),
            "frozen policy option inventory differs")
    supplied = {o["option_id"]: o for o in policy["options"]}
    require(supplied == expected, "frozen policy metrics differ from independent DEV outcomes")
    selected = min(expected, key=lambda key: (expected[key]["errors"], expected[key]["generated_tokens"], key))
    require(policy["selected_option_id"] == selected, "frozen policy is not the canonical DEV optimum")
    domain, query = policy["domain"], policy["query"]
    require(type(domain) is dict and domain.get("schema") == "prlm.pareto-policy.v1"
            and domain.get("composition") == "independent_sum" and domain.get("metrics") == ["errors", "tokens"],
            "policy domain has different measurement semantics")
    require(type(domain.get("context")) is dict and domain["context"].get("dev_question_ids") == dev_ids
            and domain["context"].get("rows_sha256") == policy["source_rows_sha256"],
            "policy measurement context binds another DEV population")
    expected_options = [{"id": name, "values": [value["errors"], value["generated_tokens"]],
                         "payload": {"model_key": value["model_key"], "method": value["method"]}}
                        for name, value in sorted(expected.items())]
    groups = domain.get("groups")
    require(type(groups) is list and len(groups) == 1 and type(groups[0]) is dict
            and set(groups[0]) == {"id", "options"} and groups[0]["id"] == "route"
            and type(groups[0]["options"]) is list and all(type(option) is dict and type(option.get("id")) is str
                                                        for option in groups[0]["options"]),
            "optimizer route inventory differs")
    require(sorted(groups[0]["options"], key=lambda item: item["id"]) == expected_options,
            "optimizer domain differs from independently measured options")
    normalized_domain = {**domain, "groups": [{"id": "route", "options": expected_options}]}
    require(query == {"upper_bounds": [], "lexicographic_minimize": ["errors", "tokens"]}, "optimizer query differs")
    from journal_policy import validate_revision
    revision = validate_revision(policy["revision"])
    require(revision["certificate"]["domain"] == normalized_domain and revision["query"] == query
            and revision["status"] == "closed", "Journal policy revision binds another domain/query")
    selected_row = revision["selection"]["selected"]
    require(selected_row["choices"] == [selected]
            and selected_row["values"] == [expected[selected]["errors"], expected[selected]["generated_tokens"]],
            "Journal revision selected a different policy")
    try:
        frozen = datetime.fromisoformat(policy["frozen_at"].replace("Z", "+00:00"))
        require(frozen.utcoffset() is not None, "timezone-aware policy freeze required")
        if run is not None:
            started = datetime.fromisoformat(run["first_eval_started_at"].replace("Z", "+00:00"))
            require(started.utcoffset() is not None and frozen <= started, "policy frozen after evaluation began")
    except (AttributeError, TypeError, KeyError) as exc:
        raise ValueError("invalid policy freeze chronology") from exc
    seen_eval = False
    first_eval = {}
    for row in rows:
        if row["benchmark"] != "gsm8k": continue
        if row["split"] == "eval":
            seen_eval = True
            first_eval.setdefault(row["question_id"], row["model_key"] + ":" + row["method"])
        elif row["split"] == "dev":
            require(not seen_eval, "DEV observations appear after evaluation began")
    require(all(value == selected for value in first_eval.values()), "frozen policy was not executed before comparator work")
    return {"verified": True, "dev_questions": len(dev_ids), "options": len(expected),
            "selected_option_id": selected, "independently_recomputed_options": list(expected.values()),
            "journal_revision_sha256": revision["sha256"], "eval_questions_selected_first": len(first_eval),
            "answer_parser_independently_reexecuted": True, "clock_externally_authenticated": False,
            "test_labels_used_for_selection": False, "scope": "Canonical finite DEV choice and retained execution order; no population-optimality claim."}


def analyze_policy(rows, judgments, policy):
    """Compare the already-frozen configuration with every fixed EVAL option."""
    eligible = [row for row in rows if row["benchmark"] == "gsm8k" and row["split"] == "eval"]
    require(bool(eligible), "nonempty fresh-question evaluation required")
    require(all(row["run_id"] in judgments and type(judgments[row["run_id"]]) is bool for row in eligible), "missing paired held-out judgments")
    options = {item["option_id"] for item in policy["options"]}
    tables = {name: {} for name in options}
    for row in eligible:
        name = row["model_key"] + ":" + row["method"]
        require(name in tables and row["question_id"] not in tables[name], "undeclared or duplicate held-out option")
        tables[name][row["question_id"]] = row
    ids = sorted({row["question_id"] for row in eligible})
    require(all(set(table) == set(ids) for table in tables.values()), "incomplete cross-model paired evaluation")
    selected = policy["selected_option_id"]
    require(selected in tables, "selected policy absent from evaluation")
    chosen = [tables[selected][q] for q in ids]
    outcomes = [judgments[row["run_id"]] for row in chosen]
    comparisons = {}
    for name, table in sorted(tables.items()):
        reference = [table[q] for q in ids]
        comparisons[name] = {**paired(outcomes, [judgments[row["run_id"]] for row in reference]),
            "selected_generated_tokens": sum(len(row["output_ids"]) for row in chosen),
            "reference_generated_tokens": sum(len(row["output_ids"]) for row in reference)}
    return {"schema": "prlm.idol-hf-heldout-policy.v1", "selected_option_id": selected,
            "question_ids": ids, "comparisons": comparisons,
            "all_comparator_collection_tokens": sum(len(row["output_ids"]) for row in eligible),
            "selection_scope": "Frozen DEV choice applied to paired EVAL questions; comparator generation is additional research cost.",
            "heldout_winner_promoted": False, "multiple_comparisons_adjusted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    args = parser.parse_args()
    print(json.dumps(verify(args.directory), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
