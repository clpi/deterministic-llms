"""Offline audit of the actual Idol/HF experiment's durable evidence.

Historical Journal interpreters are rerun from a temporary database copy, using
the source-matched registry. Tokenization is a strict lookup of already retained
prompt/token pairs; this does not independently rerun Hugging Face's tokenizer.
No model, provider, or paid inference callback is available to this verifier.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import sqlite3
import struct
import tempfile

import context_compiler as X
import idol_inference as D
import idol_prlm_verify as V
import incremental_journal as J
import incremental_runtime as R
import journal_inference as I
import journal_policy as P


def read(root, name):
    return V._json(V.artifact(root, name).read_bytes())


def key(namespace, kind, identity):
    return R.canonical(namespace) + "/" + kind + "/" + R.canonical(identity)


def totals(facts):
    """Recompute balances directly from admitted intent records."""
    configuration = facts[key("execution", "configuration", "")]
    capacities = configuration["capacities"]
    V.require(type(capacities) is dict and set(capacities) == {"generated_tokens"}
              and V.integer(capacities["generated_tokens"], minimum=0), "unexpected execution resource pool")
    spent = held = 0
    for name, intent in facts.items():
        if not name.startswith('"execution"/intent/'):
            continue
        V.require(intent["reservation"] == {"generated_tokens": intent["action"]["identity"]["worst_case_cost"]},
                  "intent reservation differs from admitted output ceiling")
        if intent["status"] in ("completed", "failed"):
            actual = intent["actual"]
            V.require(type(actual) is dict and set(actual) == {"generated_tokens"}
                      and V.integer(actual["generated_tokens"], minimum=0), "terminal intent charge missing")
            spent += actual["generated_tokens"]
        elif intent["status"] in ("prepared", "claimed", "uncertain"):
            V.require(intent["actual"] is None, "outstanding intent has a terminal charge")
            held += intent["reservation"]["generated_tokens"]
        else:
            V.require(intent["status"] == "canceled" and intent["actual"] is None, "unknown or malformed intent state")
    capacity = capacities["generated_tokens"]
    V.require(spent + held <= capacity, "resource pool exceeded its admitted capacity")
    return {"generated_tokens": {"capacity": capacity, "spent": spent, "held": held,
                                 "available": capacity - spent - held}}


class RetainedEncoder:
    def __init__(self, inputs, rows):
        self.inputs, self.encodings = inputs, {"": []}
        V.require(inputs.get("adapter_sha256") == D.SOURCE_SHA256,
                  "retained model uses a different generation adapter source")
        for row in rows:
            prompt, ids = row["prompt"], row["input_ids"]
            V.token_bytes(ids)
            V.require(prompt not in self.encodings or self.encodings[prompt] == ids,
                      "same pinned tokenizer assigns two encodings to one prompt")
            self.encodings[prompt] = ids

    def encode(self, text):
        V.require(text in self.encodings, "historical context requests an unretained tokenizer input")
        return list(self.encodings[text])


class History:
    def __init__(self, journal):
        self.journal, self.runtimes = journal, {}
        self.audit = journal.audit_storage()
        with journal._db() as db:
            self.events = {name: journal._event(db, name) for (name,) in db.execute("SELECT event_id FROM events")}
            self.publications = {name: V._json(body) for name, body in db.execute("SELECT event_id,body FROM publications")}
        head = journal.head("live")
        V.require(self.audit["heads"] == 1, "experiment Journal has an undeclared branch")
        self.head = head.event_id
        self.order, cursor = [], self.head
        while cursor is not None:
            self.order.append(cursor)
            cursor = self.events[cursor]["parent"]
        self.order.reverse()
        V.require(set(self.order) == set(self.events), "experiment Journal has unreachable history")

    def runtime(self, event):
        V.require(event in self.events, "required historical event is absent: " + event)
        if event not in self.runtimes:
            with self.journal._db() as db:
                self.runtimes[event] = self.journal._state(db, self.events[event]["state_id"])
        return self.runtimes[event]

    def facts(self, event):
        return self.runtime(event).export()["facts"]

    def view(self, event, node):
        return self.runtime(event).demand(node).value

    def settlement(self, row, inputs):
        """Bind the retained output to its exact claimed request and charge."""
        run_id = row["run_id"]
        event = "settle:" + run_id
        after = self.facts(event)
        before = self.facts(self.events[event]["parent"])
        attempt_key = key("inference", "attempt", run_id)
        attempt, prior = after[attempt_key], before[attempt_key]
        slot = row["model_key"] + ":" + row["method"]
        V.require(attempt["status"] == "completed" and prior["status"] == "prepared"
                  and attempt["action"] == prior["action"] and attempt["slot"] == slot,
                  "settlement does not continue its prepared invocation")
        V.require(self.facts(self.head)[attempt_key] == attempt, "completed inference attempt was rewritten later")
        bound = attempt["action"]["identity"]["invocation"]["request"]
        for field in ("prompt", "input_ids", "invocation", "method", "model_key"):
            V.require(bound[field] == row[field], "retained row differs from admitted request: " + field)
        V.require(bound["adapter_sha256"] == D.SOURCE_SHA256
                  and before["model/" + row["model_key"]] == inputs,
                  "claimed invocation binds different model or adapter sources")
        if "batch_identity" in row:
            V.require(bound["batch_identity"] == row["batch_identity"], "batch membership differs from admitted request")
        binding = self.view(self.events[event]["parent"], key("inference", "binding", slot))
        V.require(binding["status"] == "allow" and binding["action"] == attempt["action"],
                  "completed request lacked current context or authority at settlement")
        raw_row = {name: value for name, value in row.items() if name not in ("journal", "decision", "recovery")}
        observation = attempt["outcome"]
        expected_raw = {"run_id": run_id, "output_sha256": V.sha(V.token_bytes(row["output_ids"])),
                        "prompt_sha256": V.sha(V.token_bytes(row["input_ids"])),
                        "row_sha256": V.sha(V.canonical(raw_row).encode())}
        V.require(observation["raw"] == expected_raw and observation["answer"] == row["answer"]
                  and observation["answer_key"] == (None if row["answer"] is None else V.canonical(row["answer"]))
                  and observation["status"] == row["status"] and observation["consumed_cost"] == len(row["output_ids"]),
                  "durable observation does not bind the retained output row")
        expected_evidence = "idol-hf:" + V.sha(V.canonical({"run_id": run_id, "outputs": row["output_ids"]}).encode())
        V.require(observation["evidence_id"] == expected_evidence, "realized observation identity differs")
        intent_key = key("execution", "intent", attempt["intent_id"])
        intent, claimed = after[intent_key], before[intent_key]
        V.require(claimed["status"] == "claimed" and intent["status"] == "completed"
                  and claimed["fence"] == intent["fence"] and intent["worker"] == "hf-idol-worker"
                  and intent["action"] == attempt["action"] and claimed["action"] == attempt["action"]
                  and intent["actual"] == {"generated_tokens": len(row["output_ids"])},
                  "actuator claim, fence, or physical charge differs from the observation")
        V.require(self.facts(self.head)[intent_key] == intent, "settled actuator intent was rewritten later")
        envelope = after[key("inference", "observation", I.C.digest(attempt["action"]))]
        V.require(envelope["record"]["observation"] == observation
                  and envelope["origin"]["attempt"] == run_id and envelope["origin"]["event_id"] == event
                  and envelope["record_sha256"] == I.C.digest(envelope["record"]), "realized envelope origin differs")
        request = after[key("inference", "request", event)]
        V.require(request["result"] == attempt["result"] and request["request"]["observation"] == observation,
                  "idempotent settlement record differs")
        record = {"path": str(self.journal.path), "attempt": run_id, "action_key": attempt["action"]["action_key"],
                  "fence": intent["fence"], "evidence_id": observation["evidence_id"], "settlement": attempt["result"],
                  "resources_before": totals(before), "resources_after": totals(after)}
        if "journal" in row:
            V.require(all(row["journal"].get(name) == value for name, value in record.items() if name != "path"),
                      "reported Journal settlement or balances differ from durable history")
        return record, request["request"], bound

    def assert_attempts(self, expected):
        for event in self.order:
            facts = self.facts(event)
            attempts = {value["attempt"] for name, value in facts.items() if name.startswith('"inference"/attempt/')}
            V.require(attempts <= expected, "undeclared attempt appears in historical execution")
            if key("execution", "configuration", "") in facts:
                totals(facts)
        final = self.facts(self.head)
        actual = {value["attempt"] for name, value in final.items() if name.startswith('"inference"/attempt/')}
        V.require(actual == expected, "final execution attempt inventory differs")


@contextmanager
def history(path, models):
    """Replay literal retained DB bytes; never open its SQLite/WAL namespace."""
    path = Path(path)
    original = path.read_bytes()
    original_hash = V.sha(original)
    try:
        with tempfile.TemporaryDirectory(prefix="idol-offline-journal-") as temporary:
            target = Path(temporary) / "copy.sqlite"
            target.write_bytes(original)
            # Even mode=ro may create source sidecars or import unbound WAL
            # transactions. Only the transported main-file bytes are evidence.
            connection = sqlite3.connect(target)
            try:
                V.require(connection.execute("PRAGMA integrity_check").fetchone() == ("ok",),
                          "SQLite integrity check failed")
            finally:
                connection.close()
            registry, _ = D.registry(models)
            yield History(J.Journal(target, registry, cache_limit=256))
    finally:
        V.require(V.sha(path.read_bytes()) == original_hash, "verification changed the retained Journal")


def _control_row(root, row, question, journal):
    V.require(row.get("schema") == "prlm.idol-hf.control-row.v1", "invalid raw control row")
    normalized = {**row, **{name: question[name] for name in ("question_id", "benchmark", "index", "split")},
                  "schema": V.ROW_SCHEMA, "journal": journal}
    check = V.verify_row(root, normalized)
    V.require(0 in check["raw_replayed_steps"], "control's actual first logit vector was not retained")
    return check


def verify_controls(directory, *, contract=None):
    root = Path(directory).resolve()
    contract = read(root, "CONTRACT.json") if contract is None else contract
    report = read(root, "CONTROLS.json")
    questions = V.json_lines(V.artifact(root, "QUESTIONS.jsonl"))
    V.require(questions and report.get("schema") == "prlm.idol-hf.controls.v1", "control population is absent")
    by_model = {item["model_key"]: item for item in report["models"]}
    V.require(len(by_model) == len(report["models"]) and set(by_model) == set(contract["models"]),
              "control models differ from the frozen inventory")
    outcomes = []
    for model_key, declared in sorted(by_model.items()):
        folder = root / "controls" / model_key
        rows = {label: read(folder, label + ".json") for label in ("initial", "edited", "cold-reference")}
        inputs = read(root, "models/" + model_key + ".json")
        model = RetainedEncoder(inputs, list(rows.values()))
        models = {model_key: model}
        initial, edited, cold = (rows[label] for label in ("initial", "edited", "cold-reference"))
        for label, row in rows.items():
            V.require(row["run_id"] == "control/" + model_key + "/" + label
                      and row["model_key"] == model_key and row["method"] == "prlm_axes",
                      "control row belongs to another declared experiment")
            V.require(row["invocation"]["weights"] == contract["methods"]["prlm_axes"]["weights"],
                      "control axes differ from the frozen condition")
        V.require(initial["invocation"] == edited["invocation"] == cold["invocation"]
                  and initial["input_ids"] != edited["input_ids"]
                  and edited["input_ids"] == cold["input_ids"] and edited["prompt"] == cold["prompt"]
                  and edited["output_ids"] == cold["output_ids"], "edited/cold comparison has unequal conditions or outputs")
        with history(V.artifact(folder, "live.sqlite"), models) as live, history(V.artifact(folder, "cold.sqlite"), models) as rebuilt:
            initial_record, _, initial_bound = live.settlement(initial, inputs)
            edited_record, edited_request, edited_bound = live.settlement(edited, inputs)
            cold_record, _, cold_bound = rebuilt.settlement(cold, inputs)
            for label, journal in (("initial", initial_record), ("edited", edited_record), ("cold-reference", cold_record)):
                _control_row(folder, rows[label], questions[0], journal)
            V.require(edited_bound == cold_bound, "cold generation uses a different admitted decoder/batch/context request")
            for row, bound in ((initial, initial_bound), (edited, edited_bound), (cold, cold_bound)):
                request = {name: row[name] for name in ("method", "prompt", "input_ids", "invocation")}
                V.require(bound["batch_identity"] == {"schema": "prlm.idol-hf.batch.v1", "size": 1,
                    "padded_prompt_tokens": len(row["input_ids"]), "ordered_requests_sha256": D.digest(request)},
                    "single-path control batch differs from its admitted request")
            slot = model_key + ":prlm_axes"
            current = key("inference", "current", slot)
            original = live.view("settle:" + initial["run_id"], current)
            V.require(original["status"] == "current", "initial completed observation is unavailable")
            for event in ("display-edit", "restore", "query-recertified", "selective:replayed"):
                value = live.view(event, current)
                V.require(value["status"] == "current" and value["observation"] == original["observation"],
                          "unchanged semantic request does not reuse the same realization")
            # Each runtime above was restored cold from a retained state; no
            # in-memory cache from the producer is consulted.
            for event in ("revoke", "query-edit"):
                value = live.view(event, current)
                V.require(value["status"] == "deny" and value["observation"] is None,
                          "authority or stale policy still exposes the completed result")
            stale = live.view("problem-source-edit", current)
            V.require(stale["status"] in ("missing", "deny") and stale["observation"] is None,
                      "changed prompt source reuses old completed evidence")
            compiler = X.Compiler(live.runtime("problem-source-edit"), model_key)
            try:
                compiler.packet(compiler.solve())
            except (ValueError, R.ContractError):
                pass
            else:
                raise ValueError("unrefreshed source still yields a dispatchable model context")
            policy = live.view("query-recertified", key("inference-policy", "current", "route"))
            V.require(policy["status"] == "closed" and policy["new_expansions"] == 0,
                      "query-only recertification did not reuse the exact finite policy")
            first_decision = live.view("selective:original", key("inference", "selective", "original"))
            again_decision = live.view("selective:replayed", key("inference", "selective", "replayed"))
            V.require(first_decision["decision"] == again_decision["decision"], "reused decision changed its logical result")
            V.require(set(live.publications) == {"publish:original", "publish:replayed"}, "control decision publications differ")
            baseline = initial_record["resources_after"]
            for event in ("display-edit", "revoke", "restore", "query-edit", "query-recertified", "selective:replayed",
                          "problem-source-edit", "context-refresh"):
                V.require(totals(live.facts(event)) == baseline, "control-only intervention charged or reserved new model work")
            final = live.facts(live.head)
            live.assert_attempts({initial["run_id"], edited["run_id"]})
            rebuilt.assert_attempts({cold["run_id"]})
            pending = read(folder, "settlement-recovery.json")
            V.require(pending == {"event_id": "settle:" + edited["run_id"], **edited_request},
                      "recovery payload differs from the one durable settlement")
            V.require(edited["recovery"]["held_before_retry"] == edited_record["resources_before"]["generated_tokens"]["held"]
                      == edited["invocation"]["max_new"]
                      and edited["recovery"]["resources_after"] == edited_record["resources_after"],
                      "known completion lost its reservation or changed its recovered charge")
            bridge = I.Bridge(live.journal, "live")
            before_head = live.journal.head("live")
            for _ in range(2):
                repeated = bridge.settle(**{name: value for name, value in pending.items() if name != "kind"})
                V.require(repeated == edited_record["settlement"] and live.journal.head("live") == before_head,
                          "recovery retry duplicated or changed durable execution")
            final_totals = totals(final)
            V.require(final_totals == declared["resources"] and final_totals["generated_tokens"]["held"] == 0
                      and final_totals["generated_tokens"]["spent"] == len(initial["output_ids"]) + len(edited["output_ids"])
                      == declared["expected_spent_tokens"], "live control pool is not exactly settled")
            V.require(final_totals["generated_tokens"]["capacity"] == initial["invocation"]["max_new"] * 28,
                      "control pool capacity differs from its declared reservation schedule")
            V.require(totals(rebuilt.facts(rebuilt.head))["generated_tokens"]["spent"] == len(cold["output_ids"])
                      and totals(rebuilt.facts(rebuilt.head))["generated_tokens"]["held"] == 0,
                      "cold comparison pool is not exactly settled")
            audits = {"live": live.audit, "cold": rebuilt.audit}
            V.require(declared["journal_audit"] == live.audit and declared["cold_journal_audit"] == rebuilt.audit,
                      "reported storage audit disagrees with independent cold replay")
        trace = V.json_lines(V.artifact(folder, initial["native"]["trace_path"]))[0]
        rewrite = declared["conditional_axis_reweight"]
        V.require(rewrite["prefix_sha256"] == trace["prefix_sha256"]
                  and rewrite["base_sha256"] == trace["base_sha256"]
                  and rewrite["raw_base_path"] == trace["raw_base_path"]
                  and rewrite["old_weights"] == initial["invocation"]["weights"]
                  and rewrite["old_selection"] == trace["selection"] and rewrite["new_weights"] == [0, 0],
                  "conditional rewrite is not bound to the original observed prefix/vector")
        raw = gzip.decompress(V.artifact(folder, rewrite["raw_base_path"]).read_bytes())
        V.require(V.sha(raw) == rewrite["base_sha256"], "conditional rewrite logit bytes differ")
        base = [value[0] for value in struct.iter_unpack("<i", raw)]
        V.require(rewrite["new_selection"] == V.score_selection(base, initial["input_ids"], [0, 0]),
                  "conditional rewrite differs from independent integer replay")
        V.require(declared["passed"] is True and report.get("passed") is True,
                  "worker did not report successful control completion")
        outcomes.append({"model_key": model_key, "verified": True, "independent_raw_replays": 4,
            "journal_audits": audits, "generated_tokens": sum(len(row["output_ids"]) for row in rows.values()),
            "forward_passes": sum(row["metrics"]["model_forward_passes"] for row in rows.values()),
            "recovery_retries_advance_head": False, "stale_source_status_recomputed": stale["status"]})
    return {"schema": "prlm.idol-hf-control-verification.v1", "verified": True, "models": outcomes,
            "historical_views_recomputed_cold": True, "retained_sqlite_files_modified": False,
            "tokenizer_independently_reexecuted": False, "model_independently_reexecuted": False,
            "controlled_storage_fault_independently_observed": False,
            "scope": "Source-bound historical semantics, exact observation/charge bindings, idempotent recovery, and retained-vector reweight replay."}


REPLAY_SOURCE_FILES = (
    "harness/idol_inference.py", "harness/journal_inference.py", "harness/journal_policy.py",
    "harness/incremental_journal.py", "harness/incremental_runtime.py", "harness/incremental_adapters.py",
    "harness/reactive_execution.py", "harness/reactive_examples.py", "harness/selective_policy.py",
    "harness/context_compiler.py", "harness/incremental_policy.py",
    "harness/live_context.py", "harness/live_policy.py", "harness/pareto_policy.py",
)


def verify_source(bundle, *, source_root=None, expected_source_sha=None):
    """Check transport bytes, source manifest, and completion on one attempt."""
    bundle = Path(bundle).resolve()
    source_root = Path(source_root or Path(__file__).resolve().parents[1])
    transport = read(bundle, "TRANSPORT.json")
    receipt = read(bundle, "launcher/JOB_RECEIPT.json")
    source = read(bundle, "launcher/SOURCE.json")
    contract = read(bundle, "experiment/CONTRACT.json")
    run = read(bundle, "experiment/RUN.json")
    V.require(transport.get("schema") == "prlm.idol-hf.checkpoint.v1" and transport.get("final") is True,
              "complete reconstructed checkpoint required")
    for name, record in transport["files"].items():
        data = V.artifact(bundle, name).read_bytes()
        V.require(len(data) == record["bytes"] and V.sha(data) == record["sha256"],
                  "retained file differs from reconstructed transport: " + name)
    for field in ("source_sha", "contract_sha256", "attempt_id", "phase"):
        V.require(transport[field] == receipt[field], "checkpoint mixes execution attempts")
    V.require(source.get("schema") == "prlm.idol-hf.source.v1" and source["source_sha"] == receipt["source_sha"]
              and source["contract_sha256"] == receipt["contract_sha256"] == run["contract_sha256"],
              "source/worker/launcher contract identities disagree")
    V.require(expected_source_sha is None or source["source_sha"] == expected_source_sha,
              "execution used a different externally pinned source commit")
    V.require(receipt.get("schema") == "prlm.idol-hf.job.v1" and receipt.get("status") == "CHILD_COMPLETED"
              and receipt.get("child_exit_code") == receipt.get("launcher_exit_code") == 0
              and receipt.get("scope_complete") is True and run.get("completed") is True
              and run.get("phase") == receipt["phase"], "launcher or worker did not complete this experiment")
    V.require(contract == read(bundle, "launcher/CONTRACT.json"), "launcher and worker contract payloads disagree")
    names = set(REPLAY_SOURCE_FILES) | {"harness/idol_prlm_experiment.py", "harness/idol_native.py",
        "harness/value.py", "harness/value_math.py", "harness/hf_idol_run.py", "harness/hf_receipts.py",
        "tasks/IDOL_HF_E2E_CONTRACT.json"} | {contract["native"][name] for name in ("source_path", "artifact_path", "build_record_path")}
    for name in sorted(names):
        data = V.artifact(source_root, name).read_bytes()
        entry = source["files"].get(name)
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        V.require(entry is not None and entry == {"bytes": len(data), "sha256": V.sha(data), "git_blob": blob},
                  "offline replay source differs from executed source: " + name)
    # An archive may supply historical launcher/producer bytes, but it cannot
    # substitute for the interpreter modules actually loaded by this process.
    loaded_root = Path(__file__).resolve().parents[1]
    for name in REPLAY_SOURCE_FILES:
        V.require(V.sha(V.artifact(loaded_root, name).read_bytes()) == source["files"][name]["sha256"],
                  "loaded Journal interpreter differs from executed source: " + name)
    V.require(V.sha(V.artifact(source_root, "tasks/IDOL_HF_E2E_CONTRACT.json").read_bytes()) == run["contract_sha256"],
              "exact source-bound contract bytes differ")
    runtime = read(bundle, "launcher/RUNTIME.json")
    V.require(receipt["declared_image"] == runtime["declared_image"] == contract["runtime"]["image"],
              "declared runtime image differs from the contract")
    for name, version in contract["runtime"]["dependencies"].items():
        V.require(runtime["packages"].get(name) == version, "recorded runtime dependency differs: " + name)
    return {"verified": True, "source_sha": source["source_sha"], "phase": receipt["phase"],
            "attempt_id": receipt["attempt_id"], "checked_source_files": len(names),
            "transport_files": len(transport["files"]), "external_source_pin_supplied": expected_source_sha is not None,
            "public_hashes_authenticate_provider": False}


def _verify_question_journal(root, name, members, models, inputs):
    with history(V.artifact(root, name), models) as saved:
        for row in members:
            saved.settlement(row, inputs[row["model_key"]])
            publication = saved.publications["publish:selection:" + row["model_key"] + ":" + row["method"]]
            V.require(publication["receipt"]["value"] == row["decision"],
                      "reported decision differs from durable historical publication")
        saved.assert_attempts({row["run_id"] for row in members})
        final = totals(saved.facts(saved.head))["generated_tokens"]
        V.require(final["spent"] == sum(len(row["output_ids"]) for row in members) and final["held"] == 0,
                  "question Journal has unmatched charges or liabilities")
        V.require(final["capacity"] == members[0]["invocation"]["max_new"] * (len(models) * 4 + 24),
                  "question resource capacity differs from admitted experiment")
        V.require(len(saved.publications) == len(members), "question Journal has an undeclared publication")
        return {"path": name, "runs": len(members), "generated_tokens": final["spent"], "audit": saved.audit}


_WORKER_CONTEXT = None


def _initialize_journal_worker(root, models, inputs):
    # Spawned processes receive immutable input data only. SQLite connections,
    # interpreter caches, and temporary database copies are never inherited.
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = (root, models, inputs)


def _journal_worker(job):
    V.require(_WORKER_CONTEXT is not None, "Journal worker was not initialized")
    root, models, inputs = _WORKER_CONTEXT
    name, members = job
    return _verify_question_journal(root, name, members, models, inputs)


def _audit_question_jobs(root, jobs, models, inputs, workers):
    V.require(type(workers) is int and 1 <= workers <= 4, "Journal workers must be an integer from 1 through 4")
    if workers == 1 or len(jobs) <= 1:
        return [_verify_question_journal(root, name, members, models, inputs) for name, members in jobs]
    count = min(workers, len(jobs))
    results, pending, next_job = [None] * len(jobs), {}, 0
    executor = ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_initialize_journal_worker, initargs=(str(root), models, inputs))
    try:
        while next_job < count:
            pending[executor.submit(_journal_worker, jobs[next_job])] = next_job
            next_job += 1
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Observe every completed failure before submitting any more work.
            # Return order remains the original sorted question order, regardless
            # of process completion order.
            for future in sorted(completed, key=lambda item: pending[item]):
                index = pending.pop(future)
                results[index] = future.result()
            while len(pending) < count and next_job < len(jobs):
                pending[executor.submit(_journal_worker, jobs[next_job])] = next_job
                next_job += 1
        return results
    finally:
        for future in pending:
            future.cancel()
        # At most count workers can already be running; no unbounded queued
        # population survives an exception or a parent interruption.
        executor.shutdown(wait=True, cancel_futures=True)


def verify_journals(directory, *, rows=None, contract=None, workers=1):
    V.require(type(workers) is int and 1 <= workers <= 4, "Journal workers must be an integer from 1 through 4")
    root = Path(directory).resolve()
    rows = V.json_lines(V.artifact(root, "records.jsonl")) if rows is None else rows
    contract = read(root, "CONTRACT.json") if contract is None else contract
    inputs, models = {}, {}
    for name, spec in contract["models"].items():
        meta = read(root, "models/" + name + ".json")
        V.require(meta["repo"] == spec["repo"] and meta["revision"] == spec["revision"]
                  and meta["dtype"] == contract["runtime"]["dtype"]
                  and meta["attention"] == contract["runtime"]["attention"] and meta["tf32"] is False,
                  "recorded neural model/runtime identity differs")
        for filename, expected in spec["weights_sha256"].items():
            V.require(meta["files_sha256"].get(filename) == expected, "recorded model weight identity differs")
        for declared, observed in (("artifact_sha256", "wasm_sha256"), ("source_sha256", "source_sha256"),
                                   ("build_record_sha256", "build_record_sha256")):
            V.require(meta["native"][observed] == contract["native"][declared], "recorded Idol implementation identity differs")
        V.require(meta["native"]["engine"] == "wasmtime"
                  and meta["native"]["engine_version"] == contract["runtime"]["dependencies"]["wasmtime"],
                  "recorded Idol execution engine differs")
        retained = [row for row in rows if row["model_key"] == name]
        retained.extend(read(root, "controls/" + name + "/" + label + ".json")
                        for label in ("initial", "edited", "cold-reference"))
        inputs[name], models[name] = meta, RetainedEncoder(meta, retained)
    groups = defaultdict(list)
    for row in rows:
        expected_path = "journals/" + V.sha(row["question_id"].encode()) + ".sqlite"
        V.require(row["journal"]["path"] == expected_path, "question observation points at another Journal")
        groups[expected_path].append(row)
    results = _audit_question_jobs(root, sorted(groups.items()), models, inputs, workers)
    return {"verified": True, "journals": results, "attempts": len(rows),
            "tokenizer_independently_reexecuted": False, "provider_execution_independently_authenticated": False}


def verify_counters(directory, rows, controls):
    run = read(directory, "RUN.json")
    batches = defaultdict(list)
    for row in rows:
        batches[(row["model_key"], row["batch_identity"]["ordered_requests_sha256"])].append(row)
    expected = {name: {"batch_forward_calls": 0, "generated_tokens": 0} for name in run["model_counters"]}
    for (model, _), members in batches.items():
        request_fields = ("run_id", "method", "prompt", "input_ids", "invocation")
        requests = [{name: row[name] for name in request_fields} for row in members]
        width, steps = max(len(row["input_ids"]) for row in members), max(len(row["output_ids"]) for row in members)
        identity = {"schema": "prlm.idol-hf.batch.v1", "size": len(members), "padded_prompt_tokens": width,
                    "ordered_requests_sha256": D.digest(requests)}
        for row in members:
            metrics = row["metrics"]
            V.require(row["batch_identity"] == identity and metrics["batch_size"] == len(members)
                      and metrics["batch_model_forward_passes"] == steps
                      and metrics["batch_padded_token_positions"] == len(members) * (width + steps - 1)
                      and metrics["model_forward_passes"] == len(row["output_ids"]),
                      "batch shape, request ordering, or model work counters disagree")
        expected[model]["batch_forward_calls"] += steps
        expected[model]["generated_tokens"] += sum(len(row["output_ids"]) for row in members)
    for control in controls["models"]:
        expected[control["model_key"]]["batch_forward_calls"] += control["forward_passes"]
        expected[control["model_key"]]["generated_tokens"] += control["generated_tokens"]
    V.require(run["model_counters"] == expected, "run includes unaccounted model forwards or token generation")
    return {"verified": True, "paired_population_batches": len(batches), "models": expected,
            "counters_externally_authenticated": False}


def verify_bundle(directory, *, source_root=None, expected_source_sha=None, workers=1):
    """Accept one completed transported attempt, with all evidence joins checked."""
    bundle = Path(directory).resolve()
    sources = verify_source(bundle, source_root=source_root, expected_source_sha=expected_source_sha)
    root = bundle / "experiment"
    inference = V.verify(root)
    rows = V.json_lines(V.artifact(root, "records.jsonl"))
    controls = verify_controls(root)
    journals = verify_journals(root, rows=rows, workers=workers)
    counters = verify_counters(root, rows, controls)
    policy = None
    if sources["phase"] == "main":
        policy = V.audit_policy(rows, V.json_lines(V.artifact(root, "QUESTIONS.jsonl")),
                                read(root, "POLICY.json"), run=read(root, "RUN.json"))
        beginning = read(root, "EVAL_BEGIN.json")
        V.require(beginning["policy_file_sha256"] == V.sha(V.artifact(root, "POLICY.json").read_bytes())
                  and beginning["started_at"] == read(root, "RUN.json")["first_eval_started_at"],
                  "evaluation boundary does not bind the retained frozen policy file")
    return {"schema": "prlm.idol-hf-bundle-verification.v1", "verified": True,
            "sources": sources, "inference": inference, "controls": controls, "journals": journals,
            "counters": counters, "policy": policy,
            "quality_judgments_required_separately": True, "source_to_compiler_refinement_proved": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="experiment directory, or assembled bundle with --bundle")
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--source-root")
    parser.add_argument("--source-sha")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1,
                        help="independent primary Journal audit processes (default 1; at most 4)")
    args = parser.parse_args()
    result = (verify_bundle(args.directory, source_root=args.source_root, expected_source_sha=args.source_sha, workers=args.workers)
              if args.bundle else verify_controls(args.directory))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
