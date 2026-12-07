"""Retained-state tampering controls using a real local Torch/Idol fixture.

All results are synthetic CPU fixtures. They make no Hugging Face provider,
CUDA execution, or benchmark-quality claim.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def seal_transport(bundle):
    files = {}
    for path in sorted(bundle.rglob("*")):
        if path.is_file() and path.name != "TRANSPORT.json":
            data = path.read_bytes()
            files[path.relative_to(bundle).as_posix()] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    receipt = json.loads((bundle / "launcher/JOB_RECEIPT.json").read_text())
    transport = {"schema": "prlm.idol-hf.checkpoint.v1", "final": True,
                 **{name: receipt[name] for name in ("source_sha", "contract_sha256", "attempt_id", "phase")},
                 "files": files}
    (bundle / "TRANSPORT.json").write_text(json.dumps(transport))


def make_fixture(directory):
    import idol_control_verify as W
    import idol_inference as D
    import idol_native as N
    import idol_prlm_experiment as EX
    from test_idol_inference import TinyCausalLM, TinyTokenizer
    root = Path(directory)
    bundle, source = root / "bundle", root / "source"
    output = bundle / "experiment"
    output.mkdir(parents=True)
    source.mkdir()
    original = Path(__file__).resolve().parents[1]
    native = json.loads((original / "tasks/IDOL_HF_E2E_CONTRACT.json").read_text())["native"]
    selector = N.Selector()
    class Digits(TinyTokenizer):
        symbols = " 12345!~"
    files = {"model.safetensors": hashlib.sha256(b"synthetic tiny parameters").hexdigest(),
             "tokenizer.json": hashlib.sha256(b"synthetic digits tokenizer").hexdigest()}
    metadata = {"repo": "local-tiny", "revision": "test-v1", "dtype": "float32", "attention": "sdpa", "tf32": False,
                "files_sha256": files, "eos_ids": [7], "max_context_tokens": 64,
                "native": selector.identity, "adapter_sha256": D.SOURCE_SHA256}
    model = D.Model(TinyCausalLM().eval(), Digits(), metadata, selector, device="cpu")
    spec = {"repo": "local-tiny", "revision": "test-v1", "weights_sha256": {"model.safetensors": files["model.safetensors"]}}
    dataset_sha = hashlib.sha256(b"synthetic question").hexdigest()
    question = {"question_id": "gsm8k:9", "benchmark": "gsm8k", "index": 9, "split": "smoke",
                "problem": "1", "gold": "1111", "dataset_sha256": dataset_sha}
    contract = {"schema": "prlm.idol-hf.contract.v1", "models": {"tiny": spec}, "native": native,
                "runtime": {"image": "local-cpu-fixture", "dtype": "float32", "attention": "sdpa",
                            "dependencies": {"wasmtime": "51.0.0"}},
                "datasets": {"gsm8k": {"sha256": dataset_sha}}, "questions": {"gsm8k": {"dev": [9]}},
                "smoke": {"max_new": 4, "questions": {"gsm8k": {"smoke": [9]}}}, "batch": 1,
                "generation": {"gsm8k": {"max_new": 4, "stops": []}},
                "methods": {method: {"weights": [40, 80] if method == "prlm_axes" else [0, 0]} for method in D.METHODS},
                "audit": {"question_ids": ["gsm8k:9"], "steps": [0, 1]}}
    D.write_json(output / "CONTRACT.json", contract)
    D.write_json(output / "models/tiny.json", metadata)
    (output / "QUESTIONS.jsonl").write_text(D.canonical(question) + "\n")
    experiment = EX.Experiment(contract, output, {"tiny": model}, [question], "smoke", time.monotonic() + 180)
    with patch.object(EX, "prompt_for", side_effect=lambda q: "1" if q["problem"] == "1" else "2"), patch.object(EX, "log"):
        try:
            experiment.population([question])
            controlled = EX.controls(experiment, question)
        finally:
            experiment.stream.close()
    if not controlled[0]["passed"]:
        raise AssertionError("production controls failed before offline audit")
    D.write_json(source / "tasks/IDOL_HF_E2E_CONTRACT.json", contract)
    contract_sha = D.file_hash(source / "tasks/IDOL_HF_E2E_CONTRACT.json")
    run = {"schema": "prlm.idol-hf.run.v1", "phase": "smoke", "completed": True, "controls_completed": True,
           "contract_sha256": contract_sha, "expected_runs": 4, "completed_runs": 4,
           "required_audits": experiment.required_audits,
           "model_counters": {"tiny": {"batch_forward_calls": model.forward_calls, "generated_tokens": model.generated_tokens}}}
    D.write_json(output / "RUN.json", run)
    names = set(W.REPLAY_SOURCE_FILES) | {"harness/idol_prlm_experiment.py", "harness/idol_native.py",
        "harness/value.py", "harness/value_math.py", "harness/hf_idol_run.py", "harness/hf_receipts.py"} | {
        native[name] for name in ("artifact_path", "source_path", "build_record_path")}
    for name in names:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / name, target)
    entries = {}
    for name in names | {"tasks/IDOL_HF_E2E_CONTRACT.json"}:
        data = (source / name).read_bytes()
        entries[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                         "git_blob": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}
    D.write_json(bundle / "launcher/SOURCE.json", {"schema": "prlm.idol-hf.source.v1", "source_sha": "1" * 40,
        "contract_sha256": contract_sha, "files": entries})
    D.write_json(bundle / "launcher/CONTRACT.json", contract)
    D.write_json(bundle / "launcher/JOB_RECEIPT.json", {"schema": "prlm.idol-hf.job.v1", "source_sha": "1" * 40,
        "contract_sha256": contract_sha, "attempt_id": "synthetic-local-control", "phase": "smoke",
        "status": "CHILD_COMPLETED", "child_exit_code": 0, "launcher_exit_code": 0, "scope_complete": True,
        "declared_image": "local-cpu-fixture"})
    D.write_json(bundle / "launcher/RUNTIME.json", {"declared_image": "local-cpu-fixture", "packages": {"wasmtime": "51.0.0"}})
    seal_transport(bundle)
    return bundle, source


class DurableControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import wasmtime  # noqa: F401
            import torch  # noqa: F401
            import idol_control_verify as W
        except ModuleNotFoundError as error:
            raise unittest.SkipTest("optional local integration dependency: " + str(error))
        cls.W = W
        cls.directory = tempfile.TemporaryDirectory(prefix="idol-control-fixture-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.bundle, cls.source = make_fixture(cls.directory.name)

    def copied(self):
        temporary = tempfile.TemporaryDirectory(prefix="idol-control-tamper-")
        self.addCleanup(temporary.cleanup)
        target = Path(temporary.name) / "bundle"
        shutil.copytree(self.bundle, target)
        return target

    def test_complete_source_bound_bundle_and_durable_controls_are_replayed_read_only(self):
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in self.bundle.rglob("*") if p.is_file()}
        result = self.W.verify_bundle(self.bundle, source_root=self.source, expected_source_sha="1" * 40)
        self.assertTrue(result["verified"])
        self.assertEqual(result["inference"]["runs"], 4)
        self.assertEqual(result["controls"]["models"][0]["generated_tokens"], 12)
        self.assertEqual(result["journals"]["attempts"], 4)
        self.assertEqual(result["counters"]["models"]["tiny"]["generated_tokens"], 28)
        self.assertFalse(result["controls"]["controlled_storage_fault_independently_observed"])
        self.assertEqual(before, {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in self.bundle.rglob("*") if p.is_file()})

    def test_unbound_live_wal_cannot_override_retained_main_database_bytes(self):
        bundle = self.copied()
        root = bundle / "experiment"
        rows = self.W.V.json_lines(root / "records.jsonl")
        metadata = self.W.read(root, "models/tiny.json")
        models = {"tiny": self.W.RetainedEncoder(metadata, rows)}
        path = root / rows[0]["journal"]["path"]
        original = path.read_bytes()
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA wal_autocheckpoint=0")
            event, body = connection.execute("SELECT event_id,body FROM events LIMIT 1").fetchone()
            expected = json.loads(body)
            # Keep a committed, invalid transaction only in the adjacent WAL.
            # The main file still contains the exact transported evidence.
            connection.execute("UPDATE events SET body='{}' WHERE event_id=?", (event,))
            connection.commit()
            self.assertEqual(path.read_bytes(), original)
            self.assertTrue(path.with_name(path.name + "-wal").is_file())
            before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in bundle.rglob("*") if p.is_file()}
            with self.W.history(path, models) as saved:
                self.assertEqual(saved.events[event]["request"], expected["request"])
                self.assertEqual(saved.audit["events"], len(saved.events))
            self.assertEqual(before, {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in bundle.rglob("*") if p.is_file()})
        finally:
            connection.close()

    def test_claimed_success_cannot_hide_relabelled_row_recovery_or_charge(self):
        for mutation in ("answer", "recovery", "charge", "reweight"):
            with self.subTest(mutation=mutation):
                bundle = self.copied()
                root = bundle / "experiment"
                if mutation == "answer":
                    path = root / "controls/tiny/edited.json"
                    value = json.loads(path.read_text()); value.update(answer=9.0, text="9")
                elif mutation == "recovery":
                    path = root / "controls/tiny/settlement-recovery.json"
                    value = json.loads(path.read_text()); value["actual_cost"] = 3
                else:
                    path = root / "CONTROLS.json"
                    value = json.loads(path.read_text())
                    if mutation == "charge": value["models"][0]["resources"]["generated_tokens"]["spent"] = 0
                    else: value["models"][0]["conditional_axis_reweight"]["new_selection"]["score"] += 1
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    self.W.verify_controls(root)

    def test_wrong_adapter_source_and_missing_cold_evidence_are_rejected(self):
        for mutation in ("adapter", "cold"):
            with self.subTest(mutation=mutation):
                bundle = self.copied()
                root = bundle / "experiment"
                if mutation == "adapter":
                    path = root / "models/tiny.json"
                    value = json.loads(path.read_text()); value["adapter_sha256"] = "0" * 64
                    path.write_text(json.dumps(value))
                else:
                    (root / "controls/tiny/cold.sqlite").unlink()
                with self.assertRaises(ValueError):
                    self.W.verify_controls(root)

    def test_changed_durable_event_is_detected_even_with_unchanged_success_booleans(self):
        bundle = self.copied()
        root = bundle / "experiment"
        path = root / "controls/tiny/live.sqlite"
        db = sqlite3.connect(path)
        try:
            body = json.loads(db.execute("SELECT body FROM events WHERE event_id='revoke'").fetchone()[0])
            body["request"]["updates"]["allow"] = True
            db.execute("UPDATE events SET body=? WHERE event_id='revoke'", (json.dumps(body),))
            db.commit()
            # This case tampers the transported main file, unlike the
            # separate adversarial WAL-only test above.
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            db.close()
        with self.assertRaises(ValueError):
            self.W.verify_controls(root)

    def test_resealed_transport_does_not_allow_wrong_source_or_completion(self):
        for mutation in ("source", "completion", "contract"):
            with self.subTest(mutation=mutation):
                bundle = self.copied()
                path = bundle / ("launcher/SOURCE.json" if mutation == "source" else "launcher/JOB_RECEIPT.json")
                value = json.loads(path.read_text())
                if mutation == "source": value["files"]["harness/idol_inference.py"]["sha256"] = "0" * 64
                elif mutation == "completion": value["child_exit_code"] = 1
                else: value["contract_sha256"] = "0" * 64
                path.write_text(json.dumps(value)); seal_transport(bundle)
                with self.assertRaises(ValueError):
                    self.W.verify_source(bundle, source_root=self.source, expected_source_sha="1" * 40)

    def test_run_counters_cannot_omit_extra_generation(self):
        bundle = self.copied()
        root = bundle / "experiment"
        controls = self.W.verify_controls(root)
        rows = self.W.V.json_lines(root / "records.jsonl")
        path = root / "RUN.json"
        value = json.loads(path.read_text())
        value["model_counters"]["tiny"]["batch_forward_calls"] += 1
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "unaccounted model"):
            self.W.verify_counters(root, rows, controls)

    def test_real_spawned_audits_match_sequential_and_propagate_tampering(self):
        root = self.bundle / "experiment"
        rows = self.W.V.json_lines(root / "records.jsonl")
        metadata = self.W.read(root, "models/tiny.json")
        retained = rows + [self.W.read(root, "controls/tiny/" + label + ".json")
                           for label in ("initial", "edited", "cold-reference")]
        models = {"tiny": self.W.RetainedEncoder(metadata, retained)}
        inputs = {"tiny": metadata}
        name = rows[0]["journal"]["path"]
        before = hashlib.sha256((root / name).read_bytes()).hexdigest()
        # Five cold copies exercise four real processes and bounded queue
        # refill. The HF smoke benchmark also compares distinct question DBs.
        jobs = [(name, deepcopy(rows)) for _ in range(5)]
        sequential = self.W._audit_question_jobs(root, jobs, models, inputs, 1)
        parallel = self.W._audit_question_jobs(root, jobs, models, inputs, 4)
        self.assertEqual(parallel, sequential)
        bad = deepcopy(rows)
        bad[0]["text"] += " forged result"
        with self.assertRaisesRegex(ValueError, "durable observation"):
            self.W._audit_question_jobs(root, [(name, rows), (name, bad)], models, inputs, 2)
        self.assertEqual(before, hashlib.sha256((root / name).read_bytes()).hexdigest())

    def test_worker_count_cannot_exceed_bound_or_be_coerced(self):
        for workers in (0, -1, 5, True, 2.0, "2", None):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, "workers"):
                self.W.verify_journals("/not-read-for-invalid-worker-count", workers=workers)


if __name__ == "__main__":
    unittest.main()
