"""Frozen, fresh HF experiment for native Idol-facilitated PRLM execution.

This entry point runs inside an explicitly authorized, bounded HF Job. It does
not create Jobs or acquire credentials. Gold answers are used only after a path
finishes; the model API accepts public question/prompt data only. Development
selection is durably frozen before the first evaluation model call.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import idol_inference as D
from idol_native import Selector
import incremental_journal as J
import incremental_runtime as R
import journal_inference as I
import journal_policy as P
import selective_policy as S
import context_compiler as X
from reactive_execution import Refused
from reactive_examples import commit_edit


def utc():
    return datetime.now(timezone.utc).isoformat()


def log(event, value):
    print("PRLM_IDOL_" + event + " " + D.canonical(value), flush=True)


def load_questions(contract, phase, output):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    questions, datasets = [], []
    for name, spec in contract["datasets"].items():
        path = Path(hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"],
                                   repo_type="dataset", token=False))
        if D.file_hash(path) != spec["sha256"]:
            raise ValueError("frozen dataset bytes changed: " + name)
        raw = pq.read_table(path).to_pylist() if name == "gsm8k" else [json.loads(l) for l in path.read_text().splitlines() if l]
        if len(raw) != spec["population"]:
            raise ValueError("frozen dataset population changed")
        datasets.append({"benchmark": name, **spec})
        groups = contract["smoke"]["questions"].get(name, {}) if phase == "smoke" else contract["questions"][name]
        for split, indices in groups.items():
            for index in indices:
                item = raw[index]
                questions.append({"question_id": name + ":" + str(index), "benchmark": name,
                    "index": index, "split": split,
                    "problem": item["question"] if name == "gsm8k" else item["problem"],
                    "gold": item["answer"].split("####")[-1].strip() if name == "gsm8k" else item["answer"],
                    "dataset_sha256": spec["sha256"]})
    (output / "QUESTIONS.jsonl").write_text("".join(D.canonical(q) + "\n" for q in questions))
    D.write_json(output / "DATASETS.json", datasets)
    return questions


def prompt_for(question):
    if question["benchmark"] == "gsm8k":
        from value import PREFIX
        return PREFIX + "Q: " + question["problem"] + "\nA:"
    from value_math import COT_PREFIX
    return COT_PREFIX + "Problem:\n" + question["problem"] + "\n\nSolution:\n"


def parse_answer(benchmark, text):
    if benchmark == "gsm8k":
        from value import extract
        answer = extract(text)[0]
        return answer if answer is None or np.isfinite(answer) else None
    from value_math import boxed, cut_text
    return boxed(cut_text(text))


def gsm_correct(answer, gold):
    from decimal import Decimal, InvalidOperation
    try:
        return answer is not None and Decimal(str(answer).replace(",", "")) == Decimal(str(gold).replace(",", ""))
    except (InvalidOperation, ValueError):
        return False


def invocation(contract, question, model_key, method, phase):
    benchmark = contract["generation"][question["benchmark"]]
    seed = int(hashlib.sha256((question["question_id"] + ":" + model_key + ":sample").encode()).hexdigest()[:12], 16) if method == "sample" else None
    return {"seed": seed, "weights": contract["methods"][method]["weights"],
            "max_new": contract["smoke"]["max_new"] if phase == "smoke" else benchmark["max_new"],
            "stops": benchmark["stops"], "scale": 256, "repetition_window": 64, "temperature": 0.7}


def run_id(question, model_key, method, prefix=""):
    return prefix + question["question_id"] + "/" + model_key + "/" + method


class Experiment:
    def __init__(self, contract, output, models, questions, phase, deadline):
        self.contract, self.output, self.models, self.questions = contract, output, models, questions
        self.phase, self.deadline, self.sessions, self.rows = phase, deadline, {}, []
        self.domain, self.policy, self.first_eval_started_at = None, None, None
        self.required_audits = []
        (output / "journals").mkdir()
        self.stream = (output / "records.jsonl").open("x")

    def session(self, question):
        key = question["question_id"]
        if key not in self.sessions:
            maximum = self.contract["smoke"]["max_new"] if self.phase == "smoke" else self.contract["generation"][question["benchmark"]]["max_new"]
            path = self.output / "journals" / (hashlib.sha256(key.encode()).hexdigest() + ".sqlite")
            self.sessions[key] = D.Session(path, {k: v for k, v in question.items() if k != "gold"}, self.models,
                                           prompt_for(question), maximum, domain=self.domain)
        return self.sessions[key]

    def batch(self, questions, model_key, method):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("experiment wall deadline before batch")
        if questions[0]["split"] == "eval" and self.first_eval_started_at is None:
            if self.phase == "main" and self.policy is None:
                raise RuntimeError("evaluation cannot start before a frozen development policy")
            self.first_eval_started_at = utc()
            log("EVAL_BEGIN", {"policy_sha256": None if self.policy is None else self.policy["revision"]["sha256"],
                               "started_at": self.first_eval_started_at})
            D.write_json(self.output / "EVAL_BEGIN.json", {"started_at": self.first_eval_started_at,
                         "policy_file_sha256": D.file_hash(self.output / "POLICY.json") if self.policy else None})
        model, requests, claims = self.models[model_key], [], []
        for question in questions:
            session = self.session(question)
            packet = session.packet(model_key)
            spec = invocation(self.contract, question, model_key, method, self.phase)
            audited = question["question_id"] in self.contract["audit"]["question_ids"] and method.startswith("prlm_")
            if self.phase == "smoke":
                audited = method.startswith("prlm_")
            requests.append({"run_id": run_id(question, model_key, method), "method": method,
                             "prompt": packet["prompt"], "input_ids": packet["input_ids"], "invocation": spec,
                             "audit_steps": self.contract["audit"]["steps"] if audited else []})
        batch_identity = {"schema": "prlm.idol-hf.batch.v1", "size": len(requests),
                          "padded_prompt_tokens": max(len(r["input_ids"]) for r in requests),
                          "ordered_requests_sha256": D.digest([{k: v for k, v in r.items() if k != "audit_steps"} for r in requests])}
        for question, request in zip(questions, requests):
            session, slot = self.session(question), model_key + ":" + method
            session.configure(slot, model_key, request["invocation"], batch_identity)
            prepared, claim = session.prepare(slot, request["run_id"], model_key)
            session.validate_request(prepared, request)
            claims.append((session, slot, prepared, claim))
        try:
            generated = model.generate(requests, self.output, deadline=self.deadline)
        except BaseException:
            # Unknown partial outcomes keep every declared liability. They are
            # never silently turned into a zero-cost failure or rerun.
            liabilities = []
            for request, (session, slot, prepared, claim) in zip(requests, claims):
                try:
                    result = session.bridge.settle("uncertain:" + request["run_id"], request["run_id"],
                             worker="hf-idol-worker", fence=claim["fence"], status="uncertain")
                    liabilities.append({"run_id": request["run_id"], "result": result,
                                        "resources": session.bridge.actuator.status()["resources"]})
                except Exception as error:
                    liabilities.append({"run_id": request["run_id"], "persistence_error": type(error).__name__})
            D.write_json(self.output / "UNRESOLVED_LIABILITIES.json", liabilities)
            raise
        for question, request, result, (session, slot, prepared, claim) in zip(questions, requests, generated, claims):
            answer = parse_answer(question["benchmark"], result["text"])
            row = {"schema": "prlm.idol-hf.row.v1", "run_id": request["run_id"],
                   **{k: question[k] for k in ("question_id", "benchmark", "index", "split")},
                   "model_key": model_key, "method": method, "invocation": request["invocation"],
                   "prompt": request["prompt"], "input_ids": request["input_ids"], **result,
                   "answer": answer, "status": "ok" if answer is not None else "invalid",
                   "batch_identity": batch_identity,
                   "policy_sha256": None if self.policy is None else self.policy["revision"]["sha256"],
                   "selected_by_policy": self.policy is not None and self.policy["selected_option_id"] == slot}
            row["journal"] = session.settle(slot, request["run_id"], prepared, claim, row)
            row["journal"]["path"] = str(session.path.relative_to(self.output))
            decision = session.selective(slot, "selection:" + slot)
            row["decision"] = decision
            self.rows.append(row)
            self.stream.write(D.canonical(row) + "\n")
            self.stream.flush()
            if row["native"]:
                self.required_audits.extend([[row["run_id"], step] for step in request["audit_steps"] if step < len(row["output_ids"])])
            log("ROW", {"run_id": row["run_id"], "tokens": len(row["output_ids"]),
                        "status": row["status"], "native_steps": 0 if row["native"] is None else row["native"]["steps"],
                        "completed_rows": len(self.rows)})

    def population(self, questions, *, preferred=None):
        options = [(m, method) for m in self.models for method in D.METHODS]
        if preferred:
            options.sort(key=lambda x: (x[0] + ":" + x[1] != preferred, x[0], x[1]))
        for model_key, method in options:
            for benchmark in ("gsm8k", "math"):
                subset = [q for q in questions if q["benchmark"] == benchmark]
                for start in range(0, len(subset), self.contract["batch"]):
                    self.batch(subset[start:start + self.contract["batch"]], model_key, method)

    def freeze_policy(self):
        dev = {q["question_id"]: q for q in self.questions if q["split"] == "dev"}
        rows = [r for r in self.rows if r["question_id"] in dev]
        options = []
        for model_key in self.models:
            for method in D.METHODS:
                selected = [r for r in rows if r["model_key"] == model_key and r["method"] == method]
                if {r["question_id"] for r in selected} != set(dev):
                    raise RuntimeError("development policy requires every frozen comparison row")
                options.append({"option_id": model_key + ":" + method, "model_key": model_key, "method": method,
                                "errors": sum(not gsm_correct(r["answer"], dev[r["question_id"]]["gold"]) for r in selected),
                                "generated_tokens": sum(len(r["output_ids"]) for r in selected)})
        domain = D.research_domain()
        domain["context"] = {"scope": "frozen development observations only", "dev_question_ids": sorted(dev),
                              "rows_sha256": D.digest(rows)}
        domain["groups"] = [{"id": "route", "options": [{"id": o["option_id"],
                 "values": [o["errors"], o["generated_tokens"]],
                 "payload": {"model_key": o["model_key"], "method": o["method"]}} for o in options]}]
        domain = D.E.validate_domain(domain)
        query = {"upper_bounds": [], "lexicographic_minimize": ["errors", "tokens"]}
        reg, _ = D.registry(self.models)
        journal = J.Journal(self.output / "journals" / "policy.sqlite", reg)
        journal.create("live", "genesis", R.Runtime({"domain": domain, "query": query, "allow": True}, {}, reg, scope="idol-hf-dev-policy"))
        controller = P.Controller(journal, "live")
        revision = controller.update("freeze", "route", domain_key="domain", query_key="query", guards=["allow"])
        choice = revision["selection"]["selected"]["choices"][0]
        policy = {"schema": "prlm.idol-hf.policy.v1", "dev_question_ids": sorted(dev), "options": options,
                  "selected_option_id": choice, "ordering": ["errors", "generated_tokens"],
                  "revision": revision, "domain": domain, "query": query,
                  "source_rows_sha256": D.digest(rows), "frozen_before_eval": True, "frozen_at": utc(),
                  "journal_audit": journal.audit_storage()}
        D.write_json(self.output / "POLICY.json", policy)
        self.domain, self.policy = domain, policy
        log("POLICY_FROZEN", {"selected": choice, "revision_sha256": revision["sha256"], "options": options})


def controls(experiment, question):
    """Actual inference plus explicit controlled authority/storage interventions."""
    out, models, contract = experiment.output / "controls", experiment.models, experiment.contract
    out.mkdir()
    results = []
    for model_key, model in models.items():
        root = out / model_key
        root.mkdir()
        public = {k: v for k, v in question.items() if k != "gold"}
        maximum = min(96, contract["smoke"]["max_new"] if experiment.phase == "smoke" else 96)
        session = D.Session(root / "live.sqlite", public, {model_key: model}, prompt_for(question), maximum)
        slot = model_key + ":prlm_axes"
        inv = invocation(contract, question, model_key, "prlm_axes", experiment.phase)
        inv["max_new"] = maximum

        def invoke(target, label, *, fault=False):
            packet = target.packet(model_key)
            request = {"run_id": "control/" + model_key + "/" + label, "method": "prlm_axes",
                       "prompt": packet["prompt"], "input_ids": packet["input_ids"], "invocation": inv, "audit_steps": [0]}
            batch = {"schema": "prlm.idol-hf.batch.v1", "size": 1,
                     "padded_prompt_tokens": len(request["input_ids"]),
                     "ordered_requests_sha256": D.digest({k: v for k, v in request.items() if k not in ("audit_steps", "run_id")})}
            target.configure(slot, model_key, inv, batch, suffix=label)
            prepared, claim = target.prepare(slot, request["run_id"], model_key)
            target.validate_request(prepared, request)
            generated = model.generate([request], root, deadline=experiment.deadline)[0]
            answer = parse_answer(question["benchmark"], generated["text"])
            row = {"schema": "prlm.idol-hf.control-row.v1", "run_id": request["run_id"],
                   "input_ids": request["input_ids"], "invocation": inv, "prompt": request["prompt"],
                   "method": "prlm_axes", "model_key": model_key,
                   "answer": answer, "status": "ok" if answer is not None else "invalid", **generated}
            pending = None
            if fault:
                try:
                    with patch.object(target.bridge.actuator, "settle", side_effect=OSError("controlled storage outage")):
                        target.settle(slot, request["run_id"], prepared, claim, row)
                except I.SettlementPending as error:
                    pending = error.recovery
                if pending is None:
                    raise AssertionError("controlled storage failure did not preserve recovery")
                D.write_json(root / "settlement-recovery.json", pending)
                held = target.bridge.actuator.status()["resources"]["generated_tokens"]["held"]
                if held != maximum:
                    raise AssertionError("known result lost its outstanding reservation")
                target = target.reopen()
                before = model.forward_calls
                target.bridge.settle(**{k: v for k, v in pending.items() if k != "kind"})
                if before != model.forward_calls:
                    raise AssertionError("settlement recovery repeated the model call")
                row["recovery"] = {"controlled_fault": True, "held_before_retry": held,
                                    "new_model_forwards_on_retry": 0,
                                    "resources_after": target.bridge.actuator.status()["resources"]}
            else:
                row["journal"] = target.settle(slot, request["run_id"], prepared, claim, row)
            D.write_json(root / (label + ".json"), row)
            return target, row

        session, original = invoke(session, "initial")
        initial = session.bridge.current(slot).value
        before_calls, before_tokens = model.forward_calls, model.generated_tokens
        original_decision = session.selective(slot, "original")
        session.edit("display-edit", {"display": "detailed"})
        unrelated = session.bridge.current(slot).value
        session = session.reopen()
        restarted = session.bridge.current(slot).value
        session.edit("revoke", {"allow": False})
        revoked = session.bridge.current(slot).value
        refused = False
        try:
            session.prepare(slot, "revoked-attempt", model_key)
        except (Refused, R.ContractError):
            refused = True
        session.edit("restore", {"allow": True})
        old_revision = session.policy.current("route").value["revision"]
        session.edit("query-edit", {"query": {"upper_bounds": [], "lexicographic_minimize": ["tokens", "errors"]}})
        stale = session.bridge.current(slot).value
        revised = session.policy.update("query-recertified", "route", domain_key="domain", query_key="query",
                                         guards=["allow"], previous=old_revision)
        restored = session.bridge.current(slot).value
        cached_decision = session.selective(slot, "replayed")
        reuse = {"unrelated_edit_reuses_original": unrelated["observation"] == initial["observation"],
                 "restart_reuses_original": restarted["observation"] == initial["observation"],
                 "authority_revoked_status": revoked["status"], "authority_dispatch_refused": refused,
                 "stale_policy_status": stale["status"],
                 "recertification_reuses_original": restored["observation"] == initial["observation"],
                 "query_new_expansions": revised["certificate"]["new_expansions"],
                 "logical_decision_equal": original_decision["decision"] == cached_decision["decision"],
                 "new_model_forwards": model.forward_calls - before_calls,
                 "new_generated_tokens": model.generated_tokens - before_tokens}
        # Reweight an actual observed first-step logit vector. This conditional
        # rewrite performs no model call and is not a new independent sample.
        trace = json.loads((root / original["native"]["trace_path"]).read_text().splitlines()[0])
        base = np.frombuffer(gzip.decompress((root / trace["raw_base_path"]).read_bytes()), dtype="<i4").astype(np.int64)
        features = D.axis_features(original["input_ids"], len(base))
        weights = np.array([0, 0], dtype=np.int64)
        changed_selection = model.selector.select(base, features, weights)
        conditional_reweight = {"prefix_sha256": D.token_hash(original["input_ids"]),
            "base_sha256": trace["base_sha256"], "raw_base_path": trace["raw_base_path"],
            "old_weights": trace["weights"], "new_weights": weights.tolist(),
            "old_selection": trace["selection"], "new_selection": changed_selection,
            "equals_full_integer_reference": changed_selection == D.reference_selection(base, features, weights),
            "new_model_forwards": model.forward_calls - before_calls}
        # Edit a real source, explicitly refresh its context item, and compare
        # the maintained result with an independently cold generation.
        changed_problem = question["problem"] + "\nShow the arithmetic clearly."
        session.edit("problem-source-edit", {"problem": changed_problem})
        stale_context = session.bridge.current(slot).value
        stale_context_refused = False
        try:
            session.prepare(slot, "stale-source-attempt", model_key)
        except (Refused, R.ContractError):
            stale_context_refused = True
        changed_question = {**public, "problem": changed_problem}
        changed_prompt = prompt_for(changed_question)
        def refresh(runtime):
            X.Compiler(runtime, model_key).update_item("prompt", X.item(changed_prompt, {}, covers=["task"],
                guards=["context-allowed"], bindings={"problem": X.value_digest(changed_problem)}))
        commit_edit(session.journal, "live", "context-refresh", refresh)
        session, edited = invoke(session, "edited", fault=True)
        cold = D.Session(root / "cold.sqlite", changed_question, {model_key: model}, changed_prompt, maximum)
        cold, rebuilt = invoke(cold, "cold-reference")
        source_edit = {"stale_context_status": stale_context["status"],
                       "stale_context_observation_absent": stale_context["observation"] is None,
                       "stale_context_dispatch_refused": stale_context_refused,
                       "edited_prompt_differs": original["input_ids"] != edited["input_ids"],
                       "warm_equals_cold_tokens": edited["output_ids"] == rebuilt["output_ids"],
                       "edited_new_tokens": len(edited["output_ids"]),
                       "cold_reference_new_tokens": len(rebuilt["output_ids"]),
                       "known_settlement_recovered_without_generation": edited["recovery"]["new_model_forwards_on_retry"] == 0}
        resources = session.bridge.actuator.status()["resources"]
        check = {"model_key": model_key, "reuse": reuse, "conditional_axis_reweight": conditional_reweight,
                 "source_edit": source_edit, "resources": resources,
                 "expected_spent_tokens": len(original["output_ids"]) + len(edited["output_ids"]),
                 "journal_audit": session.journal.audit_storage(), "cold_journal_audit": cold.journal.audit_storage()}
        check["passed"] = (all(reuse[k] for k in ("unrelated_edit_reuses_original", "restart_reuses_original",
            "authority_dispatch_refused", "recertification_reuses_original", "logical_decision_equal"))
            and reuse["authority_revoked_status"] == "deny" and reuse["stale_policy_status"] == "deny"
            and reuse["new_model_forwards"] == reuse["new_generated_tokens"] == reuse["query_new_expansions"] == 0
            and conditional_reweight["equals_full_integer_reference"] and conditional_reweight["new_model_forwards"] == 0
            and source_edit["stale_context_status"] == "missing"
            and source_edit["stale_context_observation_absent"] and source_edit["stale_context_dispatch_refused"]
            and source_edit["edited_prompt_differs"] and source_edit["warm_equals_cold_tokens"]
            and source_edit["known_settlement_recovered_without_generation"]
            and resources["generated_tokens"]["spent"] == check["expected_spent_tokens"]
            and resources["generated_tokens"]["held"] == 0)
        results.append(check)
        D.write_json(experiment.output / "CONTROLS.json", {"schema": "prlm.idol-hf.controls.v1", "models": results,
                                                         "passed": all(r["passed"] for r in results)})
        log("CONTROLS", {"model_key": model_key, "passed": check["passed"]})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--phase", choices=("smoke", "main"), default="main")
    args = parser.parse_args(argv)
    output = Path(args.outdir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("fresh output directory required; historical evidence cannot be overwritten")
    output.mkdir(parents=True, exist_ok=True)
    if any(os.environ.get(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")):
        raise ValueError("model worker must not receive a Hugging Face credential")
    contract = json.loads(Path(args.contract).read_text())
    contract_sha = D.file_hash(args.contract)
    D.write_json(output / "CONTRACT.json", contract)
    started, deadline = utc(), time.monotonic() + args.seconds
    receipt = {"schema": "prlm.idol-hf.run.v1", "phase": args.phase, "completed": False,
               "controls_completed": False, "contract_sha256": contract_sha, "started_at": started,
               "expected_runs": 0, "completed_runs": 0}
    experiment = None
    try:
        selector = Selector()
        if selector.identity["wasm_sha256"] != contract["native"]["artifact_sha256"]:
            raise ValueError("native selector differs from frozen experiment contract")
        questions = load_questions(contract, args.phase, output)
        models = {}
        for key, spec in contract["models"].items():
            models[key] = D.Model.load(spec, selector)
            D.write_json(output / "models" / (key + ".json"), models[key].inputs)
            log("MODEL_LOADED", {"model_key": key, "revision": spec["revision"], "native": selector.identity})
        receipt["expected_runs"] = len(questions) * len(models) * len(D.METHODS)
        experiment = Experiment(contract, output, models, questions, args.phase, deadline)
        if args.phase == "smoke":
            experiment.population(questions)
        else:
            experiment.population([q for q in questions if q["split"] == "dev"])
            experiment.freeze_policy()
            experiment.population([q for q in questions if q["split"] == "eval"], preferred=experiment.policy["selected_option_id"])
            experiment.population([q for q in questions if q["split"] == "reused"])
        controlled = controls(experiment, questions[0])
        receipt["controls_completed"] = len(controlled) == len(models) and all(c["passed"] for c in controlled)
        receipt["completed_runs"] = len(experiment.rows)
        receipt["required_audits"] = experiment.required_audits
        receipt["first_eval_started_at"] = experiment.first_eval_started_at
        receipt["model_counters"] = {k: {"batch_forward_calls": v.forward_calls, "generated_tokens": v.generated_tokens} for k, v in models.items()}
        receipt["completed"] = receipt["completed_runs"] == receipt["expected_runs"] and receipt["controls_completed"]
        if not receipt["completed"]:
            raise RuntimeError("fresh empirical acceptance contract did not close")
    except BaseException as error:
        receipt["failure"] = {"type": type(error).__name__, "message": str(error)[:1000]}
        raise
    finally:
        if experiment is not None:
            experiment.stream.close()
            receipt["completed_runs"] = len(experiment.rows)
            receipt["required_audits"] = experiment.required_audits
        receipt["finished_at"] = utc()
        D.write_json(output / "RUN.json", receipt)
        log("RUN_END", receipt)


if __name__ == "__main__":
    main()
