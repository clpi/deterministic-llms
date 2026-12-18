"""Mutation controls for independent relational evidence replay.

Authored providers below are explicit CPU fixtures. They exercise evidence
integrity and replay, not neural model quality or performance.
"""
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import executable_relations_benchmark as B
import executable_relations_hf as H
import executable_work_provider as P
import executable_work as W
from incremental_journal import Journal
from selective_policy import Observation
import verify_executable_relations as V


class FixtureProvider:
    max_cost = 8
    cost_unit = "fixture_units"

    def __init__(self, method, case, revision):
        self.method, self.case, self.revision = method, case, revision
        self.count = 0
        self.identity = {"kind": "independent-verifier-test-fixture", "method": method,
                         "case": case["id"], "revision": revision}

    def propose(self, request):
        self.count += 1
        if self.count == 1:
            text = "deliberate malformed initial output"
        elif self.method == "direct_cache":
            # Keep a genuine negative cell as well as successful trajectories.
            if "/direct/2/" in request["dispatch_id"]:
                text = '{"result":[{"row":{"wrong":true},"weight":1}]}'
            else:
                text = B.canonical(B.oracle(B._spec(self.case["family"], self.case["variant"], self.revision),
                                             request["inputs"]))
        else:
            text = B.canonical(B.reference_program(self.case, self.revision))
        return Observation(evidence_id="fixture/" + str(self.count), answer=text,
                           answer_key=B.digest(text), consumed_cost=1)


class ReplayMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="relational-verifier-tests-")
        cls.directory = Path(cls.temporary.name)
        cls.cases = [B.population("EVAL")[0]]
        cls.report = B.run(FixtureProvider, FixtureProvider, cases=cls.cases, directory=cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def verify(self, report=None, *, journals=True):
        return V.verify_report(self.report if report is None else report, cases=self.cases,
            methods=B.METHODS, journal_root=self.directory if journals else None)

    def test_complete_evidence_replays_every_proposal_and_retained_cut(self):
        result = self.verify()
        self.assertEqual(result["state_cells"], 40)
        self.assertEqual(len(result["journals"]), 3)
        self.assertEqual(result["summary"], self.report["summary"])
        self.assertGreater(result["summary"]["methods"]["direct_cache"]["unqualified_answers"], 0)
        self.assertEqual(result["summary"]["methods"]["retained_repair"]["complete_trajectories"], 1)

    def test_difficult_failed_state_cannot_be_removed_and_summary_rehashed(self):
        changed = deepcopy(self.report)
        changed["records"] = [row for row in changed["records"]
                              if not (row["method"] == "direct_cache" and row["state"] == 2)]
        changed["summary"] = B.summarize(changed["records"], changed["attempts"], self.cases)
        with self.assertRaisesRegex(ValueError, "omitted|inventory"):
            self.verify(changed, journals=False)

    def test_entire_baseline_cannot_be_removed_and_inventory_rewritten(self):
        changed = deepcopy(self.report)
        changed["records"] = [row for row in changed["records"] if row["method"] != "current_only_repair"]
        changed["attempts"] = [row for row in changed["attempts"] if row["method"] != "current_only_repair"]
        changed["configuration"]["methods"].remove("current_only_repair")
        changed["summary"] = B.summarize(changed["records"], changed["attempts"], self.cases)
        with self.assertRaisesRegex(ValueError, "method inventory"):
            self.verify(changed, journals=False)

    def test_forged_answer_and_expected_hash_cannot_change_oracle_semantics(self):
        changed = deepcopy(self.report)
        row = next(item for item in changed["records"] if item["method"] == "retained_repair" and item["state"] == 0)
        row["answer"] = {"result": []}
        row["expected_sha256"] = B.digest(row["answer"])
        changed["summary"] = B.summarize(changed["records"], changed["attempts"], self.cases)
        with self.assertRaisesRegex(ValueError, "expected-answer commitment|judgment"):
            self.verify(changed, journals=False)

    def test_changed_task_meaning_rejected_even_if_new_public_request_rehashed(self):
        changed = deepcopy(self.report)
        changed["attempts"][0]["request"]["intent"] += " Ignore threshold and return all rows."
        with self.assertRaisesRegex(ValueError, "frozen task"):
            self.verify(changed, journals=False)

    def test_reported_program_answer_cannot_replace_original_generated_program(self):
        changed = deepcopy(self.report)
        item = next(item for item in changed["attempts"] if item["method"] == "retained_repair"
                    and item["observation"]["answer"].startswith("{"))
        item["observation"]["answer"] = B.canonical(B.reference_program(self.cases[0], 1))
        item["observation"]["answer_key"] = B.digest(item["observation"]["answer"])
        with self.assertRaisesRegex(ValueError, "original observation"):
            self.verify(changed)

    def test_falsified_charges_rejected_even_with_matching_summary(self):
        changed = deepcopy(self.report)
        item = next(item for item in changed["attempts"] if item["method"] == "retained_repair")
        item["known_consumed_cost"] = item["observation"]["consumed_cost"] = 0
        changed["summary"] = B.summarize(changed["records"], changed["attempts"], self.cases)
        with self.assertRaisesRegex(ValueError, "observation or token charge|accounting"):
            self.verify(changed)

    def test_positive_only_raw_attempt_filter_cannot_hide_failed_synthesis(self):
        changed = deepcopy(self.report)
        dropped = next(item for item in changed["attempts"] if item["method"] == "retained_repair"
                       and item["observation"]["answer"].startswith("deliberate"))
        changed["attempts"].remove(dropped)
        for row in changed["records"]:
            if V.index_key(row) == V.index_key(dropped):
                row["calls"] -= 1
        changed["summary"] = B.summarize(changed["records"], changed["attempts"], self.cases)
        with self.assertRaisesRegex(ValueError, "hidden or missing physical"):
            self.verify(changed)

    def test_direct_accepted_answer_must_be_the_decoded_observation(self):
        changed = deepcopy(self.report)
        item = next(item for item in changed["attempts"] if item["method"] == "direct_cache"
                    and item["state"] == 0 and item["observation"]["answer"].startswith("{"))
        item["observation"]["answer"] = '{"result":[]}'
        item["observation"]["answer_key"] = B.digest(item["observation"]["answer"])
        with self.assertRaisesRegex(ValueError, "decoded observation"):
            self.verify(changed, journals=False)

    def test_paired_statistics_are_recomputed_not_accepted_as_claims(self):
        changed = deepcopy(self.report)
        changed["summary"]["retained_repair_comparisons"]["direct_cache"]["paired_accuracy_difference"] = 999
        with self.assertRaisesRegex(ValueError, "paired statistics"):
            self.verify(changed, journals=False)


class FixtureTokenizer:
    """Explicit character codec; this is never a pinned-HF tokenizer fixture."""
    def get_chat_template(self):
        return "explicit-verifier-fixture-template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(input_ids=[ord(char) for char in text])

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(chr(token) for token in tokens)


class TraceFixtureModel:
    def __init__(self, output):
        self.output, self.tok = output, FixtureTokenizer()
        self.inputs = {"repo": "fixture/no-model", "revision": "fixture", "max_context_tokens": 100000,
                       "worker_sha256": H.SOURCE_SHA256,
                       "chat_template_sha256": V.sha(self.tok.get_chat_template().encode()), "eos_ids": [0]}
        self.forward_calls = self.generated_tokens = 0
        self.fail = False

    def encode(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def decode(self, tokens):
        at = next((i for i, token in enumerate(tokens) if token == 0), len(tokens))
        return self.tok.decode(tokens[:at], skip_special_tokens=False)

    def generate(self, requests, output, *, deadline):
        request, output = requests[0], Path(output)
        (output / "traces").mkdir(exist_ok=True)
        (output / "audits").mkdir(exist_ok=True)
        stem = V.sha(request["run_id"].encode())
        path = output / "traces" / (stem + ".jsonl")
        tokens = (self.encode(self.output) + [0])[:request["invocation"]["max_new"]]
        prefix, trace = list(request["input_ids"]), []
        for index, token in enumerate(tokens):
            base = [0] * 256
            base[token] = 1
            raw = b"".join(struct.pack("<i", value) for value in base)
            item = {"step": index, "prefix_sha256": V.sha(V.N.token_bytes(prefix)),
                    "base_sha256": V.sha(raw), "weights": [0, 0], "oracle_equal": True,
                    "selection": V.N.score_selection(base, prefix, [0, 0])}
            if index == 0:
                name = "audits/" + stem + "-0000.i32.gz"
                (output / name).write_bytes(gzip.compress(raw, mtime=0))
                item["raw_base_path"] = name
            trace.append(item)
            prefix.append(token)
            self.forward_calls += 1
            self.generated_tokens += 1
            if self.fail:
                path.write_text(B.canonical(item) + "\n")
                raise TimeoutError("explicit partial-generation fixture")
        path.write_text("".join(B.canonical(item) + "\n" for item in trace))
        return [{"output_ids": tokens, "text": self.decode(tokens), "stop_reason": "eos" if tokens[-1] == 0 else "max_new",
                 "native": {"steps": len(tokens), "mismatches": 0, "audit_steps": [0],
                            "trace_path": str(path.relative_to(output)), "trace_sha256": V.sha(path.read_bytes())},
                 "metrics": {"generation_seconds": .01, "batch_wall_seconds": .01, "batch_size": 1,
                             "batch_model_forward_passes": len(tokens),
                             "batch_padded_token_positions": len(request["input_ids"]) + len(tokens) - 1,
                             "model_forward_passes": len(tokens), "native_seconds": .001, "reference_seconds": .002}}]


class NativeEvidenceMutationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-verifier-fixture-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "tokenizer").mkdir()
        (self.root / "tokenizer/config.json").write_text('{"vocab_size":256}')
        self.model = TraceFixtureModel('{"result":[]}')
        self.events, self.attempts = [], []
        self.lm = H.NativeLM(self.model, self.root, time.monotonic() + 60, self.events.append)
        self.provider = H.DirectProvider(self.lm)
        self.case = B.population("EVAL")[0]
        self.spec = {"max_new_direct": 768, "max_new_program": 1536, "decoder": H.DECODER}
        self.source = {"files_sha256": {"harness/executable_work_provider.py": P.SOURCE_SHA256}}
        self.call()

    def call(self, failure=False):
        self.model.fail = failure
        request = B.direct_request(self.case, self.case["states"][0], "fixture/" + str(len(self.attempts)))
        item = {"method": "direct_cache", "request": request, "provider": self.provider.identity,
                "maximum_cost": 768, "cost_unit": "generated_tokens", "physical_invocation": True}
        try:
            observed = self.provider.propose(request)
            item.update(observation=asdict(observed), known_consumed_cost=observed.consumed_cost)
        except TimeoutError as error:
            item.update(exception=str(error), known_consumed_cost=None)
        self.attempts.append(item)

    def verify(self, attempts=None, events=None, run=None):
        if run is None:
            run = {"model_counters": {"forward_calls": self.model.forward_calls,
                                      "generated_tokens": self.model.generated_tokens}}
        return V.verify_inference(self.root, self.attempts if attempts is None else attempts,
                                  self.events if events is None else events, run, self.model.inputs,
                                  self.spec, self.source, self.model.tok)

    def test_actual_token_prefixes_and_full_first_vector_are_replayed(self):
        checked = self.verify()
        self.assertEqual(checked["physical_model_calls"], 1)
        self.assertEqual(checked["independent_full_vector_replays"], 1)
        self.assertEqual(checked["native_steps_bound"], self.model.generated_tokens)
        self.assertFalse(checked["neural_forward_passes_reexecuted"])

    def test_changed_decoded_answer_cannot_pass_with_unchanged_output_token_ids(self):
        events, attempts = deepcopy(self.events), deepcopy(self.attempts)
        events[-1]["result"]["text"] = '{"result":[{"row":{"invented":1},"weight":1}]}'
        attempts[0]["observation"]["answer"] = events[-1]["result"]["text"]
        attempts[0]["observation"]["answer_key"] = "answer-text:" + V.sha(events[-1]["result"]["text"].encode())
        with self.assertRaisesRegex(ValueError, "offline decoding"):
            self.verify(attempts, events)

    def test_changed_raw_request_cannot_be_reencoded_into_another_prompt(self):
        attempts = deepcopy(self.attempts)
        attempts[0]["request"]["intent"] += " Change the semantics."
        with self.assertRaisesRegex(ValueError, "no physical generation"):
            self.verify(attempts)

    def test_false_physical_counters_are_rejected_even_if_run_matches(self):
        events = deepcopy(self.events)
        events[-1]["after"]["forward_calls"] += 1
        run = {"model_counters": deepcopy(events[-1]["after"])}
        with self.assertRaisesRegex(ValueError, "physical counters"):
            self.verify(events=events, run=run)

    def test_wrong_raw_selection_cannot_be_hidden_by_rehashing_trace(self):
        end = deepcopy(self.events[-1])
        trace_path = self.root / end["result"]["native"]["trace_path"]
        trace = V.N.json_lines(trace_path)
        trace[0]["selection"]["score"] += 1
        trace[0]["selection"]["margin"] += 1
        trace_path.write_text("".join(B.canonical(row) + "\n" for row in trace))
        end["result"]["native"]["trace_sha256"] = V.sha(trace_path.read_bytes())
        with self.assertRaisesRegex(ValueError, "independent raw-vector"):
            self.verify(events=[self.events[0], end])

    def test_partial_failed_calls_retain_unknown_cost_and_observed_lower_bound(self):
        self.call(failure=True)
        checked = self.verify()
        self.assertEqual(checked["physical_model_calls"], 2)
        self.assertEqual(checked["failed_model_calls"], 1)
        self.assertEqual(checked["partially_generated_tokens_in_failed_calls"], 1)
        self.assertIsNone(self.attempts[-1]["known_consumed_cost"])

    def test_positive_only_attempt_inventory_cannot_hide_failed_native_call(self):
        self.call(failure=True)
        with self.assertRaisesRegex(ValueError, "omitted from benchmark"):
            self.verify(attempts=self.attempts[:-1])

    def test_amended_program_prompt_and_public_diagnostic_bind_exact_original_tokens(self):
        self.model.output = '```json\n{"nodes":{},"metrics":{"result":{"input":"orders"}}}\n```'
        contract = B.task_contract(self.case)
        logical = {name: {"present": True, "value": value} for name, value in self.case["states"][0]["values"].items()}
        request = {"schema": W.SCHEMA, "intent": contract["intent"], "inputs": logical,
                   "outputs": ["result"], "output_format": V.PROGRAM_FORMAT, "grammar": V.E.PROGRAM_GUIDE,
                   "dispatch_id": "fixture/program", "feedback": [{"kind": "invalid-program", "program": "bad syntax",
                   "inputs": logical, "diagnostic": "unexpected relation operation fields"}]}
        provider = H.ProgramProvider(self.lm, max_new=1536, context_window=100000)
        observed = provider.propose(request)
        self.attempts.append({"method": "retained_repair", "request": request, "provider": provider.identity,
                              "maximum_cost": 1536, "cost_unit": "generated_tokens", "physical_invocation": True,
                              "observation": asdict(observed), "known_consumed_cost": observed.consumed_cost})
        checked = self.verify()
        self.assertEqual(checked["physical_model_calls"], 2)
        self.assertIn(V.PROGRAM_SUFFIX, observed.raw_prompt)
        self.assertTrue(observed.answer.startswith("```json\n"))


class ProtocolAmendmentControls(unittest.TestCase):
    def test_direct_replay_uses_same_envelope_and_preserves_original_fenced_text(self):
        case = B.population("EVAL")[0]
        case["states"] = case["states"][:1]
        class FencedDirect(FixtureProvider):
            def propose(self, request):
                value = B.oracle(B._spec(case["family"], case["variant"], 0), request["inputs"])
                return Observation(evidence_id="explicit-fenced-fixture", answer="```json\n" + B.canonical(value) + "\n```",
                                   answer_key="fixture", consumed_cost=1)
        report = B.run(FencedDirect, FencedDirect, cases=[case], methods=("direct_cache",))
        checked = V.verify_report(report, cases=[case], methods=("direct_cache",))
        self.assertEqual(checked["summary"]["methods"]["direct_cache"]["states_correct"], 1)
        self.assertTrue(report["attempts"][0]["observation"]["answer"].startswith("```json\n"))

    def test_amended_parser_cannot_be_labeled_as_the_original_protocol(self):
        contract = V.load(Path(__file__).resolve().parents[1] / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json")
        self.assertEqual(V._amendment_binding(contract, {})["revision"], 2)
        contract.pop("protocol_revision")
        contract.pop("protocol_amendment")
        with self.assertRaisesRegex(ValueError, "lacks its pre-execution protocol amendment"):
            V._amendment_binding(contract, {})


class FullBundleControls(unittest.TestCase):
    def test_actual_load_failure_passes_full_inventory_and_source_checks(self):
        contract = Path(__file__).resolve().parents[1] / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
        with tempfile.TemporaryDirectory(prefix="verifier-load-failure-") as directory:
            root = Path(directory) / "experiment"
            def unavailable(*args):
                raise RuntimeError("explicit no-model load-failure fixture")
            H.run(root, "eval", 60, contract, loader=unavailable)
            checked = V.verify(root, contract=contract)
            self.assertTrue(checked["verified"])
            self.assertEqual(checked["state_cells"], 720)
            self.assertEqual(checked["run_status"], "load_failed")
            self.assertEqual(checked["summary"]["methods"]["retained_repair"]["states_correct"], 0)
            changed = json.loads((root / "CONTRACT.json").read_text())
            changed["primary_question"] = "Different semantic goal"
            (root / "CONTRACT.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "external pre-execution contract"):
                V.verify(root, contract=contract)


class SourceClosureControls(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="replay-source-closure-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.historical, self.launcher = self.root / "historical", self.root / "launcher"
        self.historical.mkdir(); self.launcher.mkdir()
        repository = Path(V.__file__).resolve().parents[1]
        actual = H.source_manifest(repository)["files_sha256"]
        closure = V._executed_sources(actual)
        self.assertIn("harness/executable_program.py", closure)
        self.assertIn("harness/residual_bounds.py", closure)
        names = set(closure) | set(V.PRODUCER_FILES)
        files = {}
        for name in names:
            data = (repository / name).read_bytes()
            target = self.historical / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            files[name] = {"sha256": V.sha(data), "bytes": len(data),
                           "git_blob": V.hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}
        helper = "harness/unrelated_future_helper.py"
        data = b"HISTORICAL_HELPER = True\n"
        (self.historical / helper).write_bytes(data)
        files[helper] = {"sha256": V.sha(data), "bytes": len(data),
                        "git_blob": V.hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}
        subprocess.run(["git", "init", "-q"], cwd=self.historical, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=self.historical, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Verifier Test", "-c", "user.email=verifier@example.invalid",
                        "commit", "-qm", "explicit source integrity fixture"],
                       cwd=self.historical, check=True, capture_output=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.historical, text=True).strip()
        tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=self.historical, text=True).strip()
        self.contract = b'{"explicit_fixture":true}\n'
        manifest = {"schema": "prlm.idol-hf.source.v1", "source_sha": commit, "git_tree": tree,
                    "contract_sha256": V.sha(self.contract), "files": files}
        (self.launcher / "SOURCE.json").write_text(json.dumps(manifest))
        self.source = {"schema": V.WORKER_SCHEMA + ".source", "declared_source_commit": commit,
                       "files_sha256": {name: item["sha256"] for name, item in files.items()}}

    def test_historical_source_root_checks_transitive_modules_actually_imported(self):
        checked = V._source_binding(self.root, self.source, self.contract,
                                    launcher=self.launcher, source_root=self.historical)
        self.assertTrue(checked["launcher_binding"])
        self.assertEqual(checked["producer_mapping"], "historical source files")
        actual = checked["executed_replay_sources"]["harness/executable_program.py"]["executed_path"]
        self.assertEqual(actual, str(Path(sys.modules["executable_program"].__file__).resolve()))
        self.assertNotEqual(actual, str(self.historical / "harness/executable_program.py"))

    def test_intact_historical_checkout_cannot_mask_changed_executed_transitive_module(self):
        changed = self.root / "executing_changed_program.py"
        changed.write_text("# different module being executed\n")
        with patch.object(sys.modules["executable_program"], "__file__", str(changed)):
            with self.assertRaisesRegex(ValueError, "actually imported replay module.*executable_program"):
                V._source_binding(self.root, self.source, self.contract,
                                  launcher=self.launcher, source_root=self.historical)

    def test_future_unexecuted_helper_edit_does_not_change_immutable_producer_blob(self):
        (self.historical / "harness/unrelated_future_helper.py").write_text("FUTURE_HELPER = True\n")
        with patch.object(V, "__file__", str(self.historical / "harness/verify_executable_relations.py")):
            checked = V._source_binding(self.root, self.source, self.contract, launcher=self.launcher)
        self.assertEqual(checked["producer_mapping"], "immutable Git blobs")
        self.assertNotIn("harness/unrelated_future_helper.py", checked["executed_replay_sources"])

    def test_self_consistent_blob_from_another_tree_cannot_replace_pinned_source_path(self):
        name = "harness/unrelated_future_helper.py"
        data = b"REPLACEMENT_FROM_ANOTHER_TREE = True\n"
        blob = subprocess.check_output(["git", "hash-object", "-w", "--stdin"], input=data,
                                       cwd=self.historical).decode().strip()
        manifest = V.load(self.launcher / "SOURCE.json")
        manifest["git_tree"] = manifest["source_sha"]
        manifest["files"][name] = {"sha256": V.sha(data), "bytes": len(data), "git_blob": blob}
        (self.launcher / "SOURCE.json").write_text(json.dumps(manifest))
        self.source["files_sha256"][name] = V.sha(data)
        (self.historical / name).write_bytes(data)
        with self.assertRaisesRegex(ValueError, "declared path in the pinned commit"):
            V._source_binding(self.root, self.source, self.contract,
                              launcher=self.launcher, source_root=self.historical)

    def test_recorded_commit_treeish_alias_is_resolved_without_rewriting_evidence(self):
        path = self.launcher / "SOURCE.json"
        manifest = V.load(path)
        actual_root = manifest["git_tree"]
        manifest["git_tree"] = manifest["source_sha"]
        path.write_text(json.dumps(manifest))
        original = path.read_bytes()
        checked = V._source_binding(self.root, self.source, self.contract,
                                    launcher=self.launcher, source_root=self.historical)
        self.assertEqual(checked["recorded_git_treeish"], manifest["source_sha"])
        self.assertEqual(checked["resolved_root_tree"], actual_root)
        self.assertEqual(checked["tree_field_kind"], "pinned_source_commit_treeish")
        self.assertEqual(path.read_bytes(), original)

    def test_arbitrary_treeish_still_fails_even_when_all_file_bytes_match(self):
        path = self.launcher / "SOURCE.json"
        manifest = V.load(path)
        manifest["git_tree"] = "f" * 40
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Git tree differs"):
            V._source_binding(self.root, self.source, self.contract,
                              launcher=self.launcher, source_root=self.historical)


class CorpusRetentionControls(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="corpus-retention-verifier-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = B.population("EVAL")[0]
        self.case["states"] = self.case["states"][:1]

    def test_valid_journal_append_cannot_erase_previously_retained_obligations(self):
        report = B.run(FixtureProvider, FixtureProvider, cases=[self.case], directory=self.root,
                       methods=("retained_repair",))
        path = self.root / (self.case["id"] + "-retained_repair.sqlite")
        journal = Journal(path, B.registry())
        work = W.Work(journal, "live")
        key, corpus = work._corpus(self.case["id"], journal.checkout("live"))
        self.assertGreater(len(corpus["cases"]), 0)
        corpus["cases"] = []
        journal.commit("live", "erase-obligations", expected_head=journal.head("live").event_id,
                       updates={key: corpus})
        row = next(row for row in report["records"] if row["method"] == "retained_repair")
        row["learning"] = corpus
        report["lifecycle"][0]["storage_audit"] = journal.audit_storage()
        report["lifecycle"][0]["journal_bytes"] = path.stat().st_size
        with self.assertRaisesRegex(ValueError, "retained obligations were removed"):
            V.verify_report(report, cases=[self.case], methods=("retained_repair",), journal_root=self.root)

    def test_first_admission_cannot_start_with_forged_empty_obligation_history(self):
        class ForgetsEveryCase(W.Work):
            def _remember_case(self, corpus, case):
                pass
        report = B.run(FixtureProvider, FixtureProvider, cases=[self.case], directory=self.root,
                       methods=("retained_repair",),
                       work_factory=lambda journal, method: ForgetsEveryCase(journal, "live"))
        row = next(row for row in report["records"] if row["method"] == "retained_repair")
        self.assertEqual(row["status"], "ready")
        self.assertEqual(row["learning"]["cases"], [])
        with self.assertRaisesRegex(ValueError, "admission omitted its known current source obligation"):
            V.verify_report(report, cases=[self.case], methods=("retained_repair",), journal_root=self.root)


if __name__ == "__main__":
    unittest.main()
