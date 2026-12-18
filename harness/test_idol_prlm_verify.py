"""Independent retained-vector and evidence controls; no model or provider calls."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import patch

import idol_prlm_verify as V


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))


def fixture(directory, *, split="dev"):
    """Expected selections are literal arithmetic, not the verifier's oracle."""
    root = Path(directory)
    question = {"question_id": "gsm8k:9", "benchmark": "gsm8k", "index": 9,
                "split": split, "problem": "What is two plus two?", "gold": "4"}
    rows = []
    base = struct.pack("<4i", 10, 9, 8, 7)
    for method in V.METHODS:
        name = "m/" + method
        outputs = [2, 3] if method == "prlm_axes" else [0, 0]
        weights = [2, 5] if method == "prlm_axes" else [0, 0]
        row = {"schema": V.ROW_SCHEMA, "run_id": name, "question_id": "gsm8k:9", "benchmark": "gsm8k",
               "index": 9, "split": split, "model_key": "m", "method": method,
               "invocation": {"seed": 7 if method == "sample" else None, "weights": weights,
                              "max_new": 4, "stops": ["\nQuestion:"], "scale": 256, "repetition_window": 64},
               "prompt": "What is two plus two?", "input_ids": [0, 1, 0, 1], "output_ids": outputs,
               "text": "4", "answer": 4.0, "status": "ok", "stop_reason": "stop",
               "metrics": {"generation_seconds": 1.0, "native_seconds": 0.01 if method in V.PRLM_METHODS else 0,
                           "reference_seconds": 0.02 if method in V.PRLM_METHODS else 0, "model_forward_passes": 2},
               "native": None,
               "journal": {"path": "journal.sqlite", "attempt": name, "action_key": V.sha(name.encode()),
                           "fence": 1, "evidence_id": "evidence:" + name,
                           "settlement": {"status": "completed", "attempt": name, "admitted": True,
                                          "current_eligible": True, "liability_retained": False, "new_consumed_cost": 2},
                           "resources_before": {"tokens": {"capacity": 100, "spent": 0, "held": 4, "available": 96}},
                           "resources_after": {"tokens": {"capacity": 100, "spent": 2, "held": 0, "available": 98}}}}
        if method in V.PRLM_METHODS:
            trace = []
            for step, token in enumerate(outputs):
                if method == "prlm_zero":
                    selection = {"token": 0, "score": 10, "runner_up_token": 1, "runner_up_score": 9,
                                 "margin": 1, "unique": True, "visited": 4}
                elif step == 0:
                    # Prefix 0,1,0,1: rep penalties 4,4,0,0;
                    # token 0 additionally repeats the current trigram.
                    selection = {"token": 2, "score": 8, "runner_up_token": 3, "runner_up_score": 7,
                                 "margin": 1, "unique": True, "visited": 4}
                else:
                    # Prefix 0,1,0,1,2: final scores 6,5,6,7.
                    selection = {"token": 3, "score": 7, "runner_up_token": 0, "runner_up_score": 6,
                                 "margin": 1, "unique": True, "visited": 4}
                raw_name = "raw/" + V.sha((name + ":" + str(step)).encode()) + ".i32.gz"
                raw_path = root / raw_name
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_bytes(gzip.compress(base, mtime=0))
                trace.append({"step": step, "prefix_sha256": V.sha(V.token_bytes(row["input_ids"] + outputs[:step])),
                              "base_sha256": V.sha(base), "selection": selection, "weights": weights,
                              "oracle_equal": True, "raw_base_path": raw_name})
            trace_name = "traces/" + V.sha(name.encode()) + ".jsonl"
            lines(root / trace_name, trace)
            row["native"] = {"steps": 2, "mismatches": 0, "audit_steps": [0, 1],
                             "trace_path": trace_name, "trace_sha256": V.sha((root / trace_name).read_bytes())}
        rows.append(row)
    lines(root / "QUESTIONS.jsonl", [question])
    lines(root / "records.jsonl", rows)
    return rows


def trace_edit(root, row, change):
    path = Path(root) / row["native"]["trace_path"]
    trace = V.json_lines(path)
    change(trace)
    lines(path, trace)
    row["native"]["trace_sha256"] = V.sha(path.read_bytes())
    return trace


class IntegerSelectorTests(unittest.TestCase):
    def test_exact_score_with_repeated_prefix_and_no_loop(self):
        self.assertEqual(V.score_selection([10, 9, 8, 7], [0, 1, 0, 1], [2, 5]),
                         {"token": 2, "score": 8, "runner_up_token": 3, "runner_up_score": 7,
                          "margin": 1, "unique": True, "visited": 4})

    def test_stable_complete_ties_and_negative_scores(self):
        tied = V.score_selection([-10, -10, -10], [], [0, 0])
        self.assertEqual((tied["token"], tied["runner_up_token"], tied["margin"], tied["unique"]), (0, 1, 0, False))
        self.assertEqual(V.score_selection([1, 4, 3], [0] * 65, [2, 0])["score"], 4)
        boosted = V.score_selection([1, 4, 3], [0] * 65, [-2, 0])
        self.assertEqual((boosted["token"], boosted["score"]), (0, 129))

    def test_noninteger_or_out_of_vocabulary_inputs_are_not_silently_coerced(self):
        cases = [([True, 0], [], [0, 0]), ([1.0, 0], [], [0, 0]), ([1, 0], [2], [0, 0]),
                 ([1, 0], [0], [False, 0]), ([2 ** 31, 0], [], [0, 0]), ([1], [], [0, 0])]
        for base, prefix, weights in cases:
            with self.subTest(base=base, prefix=prefix, weights=weights), self.assertRaises(ValueError):
                V.score_selection(base, prefix, weights)


class ArtifactVerificationTests(unittest.TestCase):
    def test_complete_raw_replay_and_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture(directory)
            report = V.verify(directory)
            self.assertTrue(report["verified"])
            self.assertEqual((report["runs"], report["native_steps"], report["independently_replayed_raw_steps"]), (4, 4, 4))
            self.assertEqual(report["new_generated_tokens"], 8)
            self.assertFalse(report["model_logits_independently_recomputed"])
            self.assertFalse(report["sequence_optimality_established"])

    def test_hash_only_steps_are_distinguished_from_independent_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = fixture(directory, split="eval")
            for row in rows:
                if row["native"]:
                    trace_edit(directory, row, lambda trace: trace[1].pop("raw_base_path"))
                    row["native"]["audit_steps"] = [0]
            lines(Path(directory) / "records.jsonl", rows)
            report = V.verify(directory, required_audits={(r["run_id"], 0) for r in rows if r["native"]})
            self.assertEqual((report["independently_replayed_raw_steps"], report["hash_only_steps"]), (2, 2))
            self.assertFalse(report["all_native_steps_independently_replayed"])

    def test_removed_predeclared_raw_step_is_rejected_after_all_hashes_are_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = fixture(directory)
            row = rows[-1]
            trace_edit(directory, row, lambda trace: trace[1].pop("raw_base_path"))
            row["native"]["audit_steps"] = [0]
            lines(Path(directory) / "records.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "predeclared raw audit"):
                V.verify(directory)

    def test_rehashed_forged_winner_and_runner_up_fail_the_independent_oracle(self):
        for field, value in (("score", 9), ("runner_up_token", 0), ("visited", 5)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                rows = fixture(directory)
                row = rows[-1]
                def change(trace):
                    selection = trace[0]["selection"]
                    selection[field] = value
                    selection["margin"] = selection["score"] - selection["runner_up_score"]
                trace_edit(directory, row, change)
                lines(Path(directory) / "records.jsonl", rows)
                with self.assertRaises(ValueError):
                    V.verify(directory)

    def test_rehashed_wrong_prefix_or_reordered_trace_is_rejected(self):
        for change in (lambda trace: trace[0].update(prefix_sha256="0" * 64), lambda trace: trace.reverse()):
            with tempfile.TemporaryDirectory() as directory:
                rows = fixture(directory)
                trace_edit(directory, rows[-1], change)
                lines(Path(directory) / "records.jsonl", rows)
                with self.assertRaises(ValueError):
                    V.verify(directory)

    def test_reused_evidence_missing_population_and_unequal_comparator_inputs_are_rejected(self):
        for mutation in ("evidence", "coverage", "prompt", "split", "sample-seed", "null-weight"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                rows = fixture(directory)
                if mutation == "evidence": rows[1]["journal"]["evidence_id"] = rows[0]["journal"]["evidence_id"]
                elif mutation == "coverage": rows.pop(1)
                elif mutation == "prompt": rows[0]["prompt"] += " The answer is 4."
                elif mutation == "split": rows[0]["split"] = "eval"
                elif mutation == "sample-seed": rows[1]["invocation"]["seed"] = None
                else: rows[0]["invocation"]["weights"] = [1, 0]
                lines(Path(directory) / "records.jsonl", rows)
                with self.assertRaises(ValueError):
                    V.verify(directory)

    def test_known_cost_and_reservation_must_be_conserved(self):
        for mutation in ("charge", "release", "conservation", "fence", "rejected"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                rows = fixture(directory)
                journal = rows[0]["journal"]
                if mutation == "charge": journal["settlement"]["new_consumed_cost"] = 1
                elif mutation == "release":
                    journal["resources_before"]["tokens"].update(held=3, available=97)
                elif mutation == "conservation": journal["resources_after"]["tokens"]["available"] = 100
                elif mutation == "fence": journal["fence"] = 0
                else: journal["settlement"]["admitted"] = False
                lines(Path(directory) / "records.jsonl", rows)
                with self.assertRaises(ValueError):
                    V.verify(directory)

    def test_native_disagreement_and_missing_trace_are_not_successful_results(self):
        for mutation in ("mismatch", "missing"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                rows = fixture(directory)
                if mutation == "mismatch": rows[-1]["native"]["mismatches"] = 1
                else: (Path(directory) / rows[-1]["native"]["trace_path"]).unlink()
                lines(Path(directory) / "records.jsonl", rows)
                with self.assertRaises(ValueError):
                    V.verify(directory)

    def test_unsafe_paths_and_duplicate_json_fields_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = fixture(directory)
            trace_edit(directory, rows[-1], lambda trace: trace[0].update(raw_base_path="../outside.gz"))
            lines(Path(directory) / "records.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "escapes"):
                V.verify(directory)
            path = Path(directory) / "duplicate.jsonl"
            path.write_text('{"x":1,"x":2}\n')
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                V.json_lines(path)

    def test_retained_contract_prevents_whole_model_and_audit_population_drift(self):
        for mutation in (None, "model", "weights", "audit", "incomplete"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                rows = fixture(directory)
                questions = V.json_lines(root / "QUESTIONS.jsonl")
                questions[0]["dataset_sha256"] = "e" * 64
                lines(root / "QUESTIONS.jsonl", questions)
                for row in rows:
                    row["invocation"]["temperature"] = 0.7
                    if row["method"] == "sample":
                        row["invocation"]["seed"] = int(V.sha(b"gsm8k:9:m:sample")[:12], 16)
                contract = {"schema": "prlm.idol-hf.contract.v1", "models": {"m": {}},
                    "questions": {"gsm8k": {"dev": [9]}}, "datasets": {"gsm8k": {"sha256": "e" * 64}},
                    "methods": {row["method"]: {"weights": row["invocation"]["weights"]} for row in rows},
                    "generation": {"gsm8k": {"max_new": 4, "stops": ["\nQuestion:"]}},
                    "audit": {"question_ids": ["gsm8k:9"], "steps": [0, 1]}}
                run = {"schema": "prlm.idol-hf.run.v1", "phase": "main", "completed": True, "controls_completed": True,
                       "completed_runs": 4, "expected_runs": 4,
                       "required_audits": [[row["run_id"], step] for row in rows if row["native"] for step in (0, 1)]}
                if mutation == "model":
                    contract["models"]["missing-model"] = {}
                    run["expected_runs"] = 8
                elif mutation == "weights":
                    contract["methods"]["prlm_axes"]["weights"] = [1, 1]
                elif mutation == "audit": run["required_audits"].pop()
                elif mutation == "incomplete": run["completed"] = False
                lines(root / "records.jsonl", rows)
                (root / "CONTRACT.json").write_text(json.dumps(contract))
                (root / "RUN.json").write_text(json.dumps(run))
                if mutation is None:
                    self.assertTrue(V.verify(root)["frozen_contract_inventory_checked"])
                else:
                    with self.assertRaises(ValueError):
                        V.verify(root)


class AnalysisTests(unittest.TestCase):
    def test_paired_counts_and_interval_do_not_claim_zero_uncertainty_on_equal_outputs(self):
        result = V.paired([True, False, True, False], [False, True, True, False])
        self.assertEqual((result["first_only_correct"], result["second_only_correct"], result["both_correct"], result["neither_correct"]), (1, 1, 1, 1))
        self.assertEqual(result["exact_conditional_mcnemar_p"], 1)
        same = V.paired([True] * 20, [True] * 20)
        low, high = same["conservative_95pct_paired_difference_interval"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        wins = V.paired([True] * 6, [False] * 6)
        self.assertEqual(wins["exact_conditional_mcnemar_p"], 1 / 32)

    def test_all_rows_remain_in_denominator_and_labels_do_not_select_a_test_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = fixture(directory, split="eval")
            rows[1].update(status="invalid", answer=None)
            judgments = {row["run_id"]: row["status"] == "ok" for row in rows}
            report = V.analyze(rows, judgments)
            group = report["groups"]["gsm8k:eval:m"]
            self.assertEqual(group["methods"]["sample"]["questions"], 1)
            self.assertEqual(group["methods"]["sample"]["accuracy"], 0)
            self.assertEqual(group["methods"]["sample"]["invalid_answers"], 1)
            self.assertFalse(report["test_selected_policy"])
            judgments[rows[1]["run_id"]] = True
            with self.assertRaisesRegex(ValueError, "cannot be scored correct"):
                V.analyze(rows, judgments)


class AnswerParsingTests(unittest.TestCase):
    def test_frozen_gsm_rule_with_stops_explicit_answers_and_nonfinite_last_number(self):
        cases = {"work 3 and 4; The answer is 1,234.50.": 1234.5,
                 "The answer is 4.\n\nThe answer is 99": 4.0,
                 "answer -7\nQ: 100": -7.0,
                 "The answer is 4, then The answer is 5": 5.0,
                 "2 + 2 = 4": 4.0,
                 "no numeric result": None,
                 "5 then " + "9" * 400: None,
                 "3; The answer is ...": None}
        for text, expected in cases.items():
            with self.subTest(text=text[:60]):
                self.assertEqual(V.parse_answer(text, "gsm8k"), expected)

    def test_last_box_braces_and_prompt_cut_are_independent_of_symbolic_correctness(self):
        self.assertEqual(V.parse_answer(r"old \boxed{4}; now \boxed{\frac{1}{2}}", "math"), r"\frac{1}{2}")
        self.assertEqual(V.parse_answer("\\boxed{4}\n\nProblem:\n\\boxed{999}", "math"), "4")
        self.assertIsNone(V.parse_answer(r"\boxed{4} then \boxed{unfinished", "math"))
        self.assertIsNone(V.parse_answer("there are 4", "math"))
        self.assertEqual(V.exact_number("#### 1,234.50"), V.Fraction(2469, 2))
        self.assertIsNone(V.exact_number("approximately 4"))

    def test_declared_answer_cannot_be_replaced_without_changing_text(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = fixture(directory)
            rows[0]["answer"] = 999.0
            lines(Path(directory) / "records.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "independently parsed"):
                V.verify(directory)
            with self.assertRaisesRegex(ValueError, "independently parsed"):
                V.gsm_judgments(rows, V.json_lines(Path(directory) / "QUESTIONS.jsonl"))


def policy_fixture(directory):
    import incremental_journal as J
    import incremental_runtime as R
    import journal_policy as P
    templates = fixture(directory)
    questions, dev, evaluation = [], [], []
    for index, split in ((9, "dev"), (10, "dev"), (11, "eval")):
        question_id = "gsm8k:" + str(index)
        questions.append({"question_id": question_id, "benchmark": "gsm8k", "index": index,
                          "split": split, "problem": "Ånne has four.", "gold": "4"})
        ordered = sorted(templates, key=lambda row: (row["method"] != "prlm_axes", row["method"])) if split == "eval" else templates
        for source in ordered:
            row = deepcopy(source)
            row.update(run_id=question_id + ":" + row["method"], question_id=question_id, index=index,
                       split=split, prompt=questions[-1]["problem"])
            if split == "dev" and row["method"] == "greedy":
                row.update(text="3", answer=3.0)
            if row["method"] == "sample":
                row["output_ids"] = [0, 0, 0]
            if split == "eval" and row["method"] == "prlm_axes":
                row.update(text="5", answer=5.0)
            (dev if split == "dev" else evaluation).append(row)
    # Literal independent expected metrics: errors dominate tokens, then tied
    # zero/axes conditions select the lexicographically lower option ID.
    options = [{"option_id": "m:" + method, "model_key": "m", "method": method,
                "errors": 2 if method == "greedy" else 0,
                "generated_tokens": 6 if method == "sample" else 4} for method in V.METHODS]
    source_sha = V.sha(json.dumps(dev, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                  allow_nan=False).encode())
    domain = {"schema": "prlm.pareto-policy.v1", "composition": "independent_sum", "metrics": ["errors", "tokens"],
              "context": {"dev_question_ids": ["gsm8k:10", "gsm8k:9"], "rows_sha256": source_sha},
              "groups": [{"id": "route", "options": [{"id": item["option_id"],
                           "values": [item["errors"], item["generated_tokens"]],
                           "payload": {"model_key": "m", "method": item["method"]}} for item in options]}]}
    query = {"upper_bounds": [], "lexicographic_minimize": ["errors", "tokens"]}
    reg = P.install(R.Registry())
    journal = J.Journal(Path(directory) / "policy.sqlite", reg)
    journal.create("live", "genesis", R.Runtime({"domain": domain, "query": query, "allow": True}, {}, reg))
    revision = P.Controller(journal, "live").update("freeze", "route", domain_key="domain", query_key="query", guards=["allow"])
    policy = {"schema": "prlm.idol-hf.policy.v1", "dev_question_ids": ["gsm8k:10", "gsm8k:9"],
              "options": options, "selected_option_id": "m:prlm_axes", "ordering": ["errors", "generated_tokens"],
              "revision": revision, "domain": domain, "query": query, "source_rows_sha256": source_sha,
              "frozen_before_eval": True, "frozen_at": "2026-12-06T12:00:00+00:00"}
    return dev + evaluation, questions, policy, {"first_eval_started_at": "2026-12-06T12:00:01+00:00"}


class FrozenPolicyTests(unittest.TestCase):
    def test_independent_dev_optimum_unicode_rows_normalization_and_eval_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, questions, policy, run = policy_fixture(directory)
            audit = V.audit_policy(rows, questions, policy, run=run)
            self.assertEqual(audit["selected_option_id"], "m:prlm_axes")
            self.assertEqual(audit["eval_questions_selected_first"], 1)
            self.assertTrue(audit["answer_parser_independently_reexecuted"])
            report = V.analyze_policy(rows, V.gsm_judgments(rows, questions), policy)
            self.assertEqual(report["comparisons"]["m:prlm_zero"]["second_only_correct"], 1)
            self.assertFalse(report["heldout_winner_promoted"])
            self.assertEqual(report["all_comparator_collection_tokens"], 9)

    def test_policy_metric_source_tie_and_order_forgery_are_rejected(self):
        for mutation in ("metrics", "source", "tie", "late-freeze", "eval-first", "dev-late", "context", "answer"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                rows, questions, policy, run = policy_fixture(directory)
                if mutation == "metrics": policy["options"][0]["errors"] = 0
                elif mutation == "source": policy["source_rows_sha256"] = "0" * 64
                elif mutation == "tie": policy["selected_option_id"] = "m:prlm_zero"
                elif mutation == "late-freeze": run["first_eval_started_at"] = "2026-12-06T11:59:59+00:00"
                elif mutation == "eval-first": rows[-4], rows[-3] = rows[-3], rows[-4]
                elif mutation == "dev-late": rows = rows[8:] + rows[:8]
                elif mutation == "context": policy["domain"]["context"]["rows_sha256"] = "0" * 64
                else:
                    rows[0]["answer"] = 4.0
                    policy["source_rows_sha256"] = V.sha(V.canonical(rows[:8]).encode())
                with self.assertRaises(ValueError):
                    V.audit_policy(rows, questions, policy, run=run)

    def test_missing_fixed_baseline_cannot_drop_a_difficult_eval_question(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, questions, policy, _ = policy_fixture(directory)
            rows.pop()
            with self.assertRaisesRegex(ValueError, "incomplete cross-model"):
                V.analyze_policy(rows, V.gsm_judgments(rows, questions), policy)


class LocalPipelineTests(unittest.TestCase):
    def test_actual_torch_and_compiled_idol_dev_freeze_eval_records_verify(self):
        """Exercise the real worker seams; these are synthetic local results."""
        try:
            import wasmtime  # noqa: F401
            import idol_inference as D
            import idol_native as N
            import idol_prlm_experiment as EX
            from test_idol_inference import TinyCausalLM, TinyTokenizer
        except ModuleNotFoundError as error:
            self.skipTest("optional local integration dependency: " + str(error))
        class DigitTokenizer(TinyTokenizer):
            symbols = " 12345!~"
        selector = N.Selector()
        models = {}
        for key in ("m0", "m1"):
            metadata = {"repo": "local-" + key, "revision": "test-v1", "dtype": "float32",
                        "files_sha256": {"weights": "fixture", "tokenizer": "fixture"},
                        "eos_ids": [7], "max_context_tokens": 64,
                        "native": selector.identity, "adapter_sha256": D.SOURCE_SHA256}
            models[key] = D.Model(TinyCausalLM().eval(), DigitTokenizer(), metadata, selector, device="cpu")
        questions = [{"question_id": "gsm8k:" + str(index), "benchmark": "gsm8k", "index": index,
                      "split": "dev" if index < 12 else "eval", "problem": "1", "gold": "1111"}
                     for index in range(10, 14)]
        contract = {"batch": 2, "generation": {"gsm8k": {"max_new": 4, "stops": []}},
                    "methods": {method: {"weights": [32, 256] if method == "prlm_axes" else [0, 0]}
                                for method in V.METHODS},
                    "smoke": {"max_new": 4}, "audit": {"question_ids": ["gsm8k:10", "gsm8k:11"], "steps": [0, 1]}}
        with tempfile.TemporaryDirectory() as directory, patch.object(EX, "prompt_for", lambda q: q["problem"]), patch.object(EX, "log"):
            root = Path(directory)
            lines(root / "QUESTIONS.jsonl", questions)
            experiment = EX.Experiment(contract, root, models, questions, "main", time.monotonic() + 180)
            try:
                experiment.population(questions[:2])
                experiment.freeze_policy()
                experiment.population(questions[2:], preferred=experiment.policy["selected_option_id"])
            finally:
                experiment.stream.close()
            report = V.verify(root, required_audits=experiment.required_audits)
            self.assertEqual(report["runs"], 32)
            self.assertEqual(report["independently_replayed_raw_steps"], 16)
            self.assertEqual(report["native_steps"], 64)
            self.assertEqual(report["new_generated_tokens"], sum(model.generated_tokens for model in models.values()))
            rows = V.json_lines(root / "records.jsonl")
            audit = V.audit_policy(rows, questions, experiment.policy,
                                   run={"first_eval_started_at": experiment.first_eval_started_at})
            self.assertEqual(audit["eval_questions_selected_first"], 2)
            self.assertEqual(audit["options"], 8)
            analyzed = V.analyze_policy(rows, V.gsm_judgments(rows, questions), experiment.policy)
            self.assertFalse(analyzed["heldout_winner_promoted"])


if __name__ == "__main__":
    unittest.main()
