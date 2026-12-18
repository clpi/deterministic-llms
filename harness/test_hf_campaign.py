"""Synthetic complete campaign plus negative controls; never runs a model."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import hf_campaign as H


def write(path, value):
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in value))
    else:
        path.write_text(json.dumps(value))


def checkpoint_records(directory, bench, repo, persistent=False):
    """Independent fixture construction from the checkpoint recipe contract."""
    files = H.names(bench, repo)
    recipe = H._json(directory / files["manifest"])
    rows = {p: H._rows(directory / files[p]) for p in H.PHASES}
    records = {}
    for phase in H.PHASES:
        stage = "reward" if phase == "stack" else phase
        for start in range(0, len(recipe["ids"]), 32):
            portion = rows[phase][start:start + 32]
            if phase == "stack":
                inputs = dict(source=H.digest(rows["extra"][start:start + 32]),
                              reward=portion[0]["prm_inputs"], code=recipe["source_sha256"])
                if persistent:
                    inputs.update(prepare_code=recipe["harness_sha256"]["value_stack.py"],
                                  questions=recipe["problem_sha256"])
            else:
                inputs = dict(recipe=recipe, stage=stage, start=start)
                if phase != "base":
                    inputs["source"] = H.digest(rows["base"])
            name = f"checkpoints/{bench}-{repo.replace('/', '_')}/{stage}-{start}.json"
            records[name] = dict(input_sha256=H.digest(inputs), row_sha256=H.digest(portion),
                                 ids=recipe["ids"][start:start + 32])
    write(directory / files["checkpoints"], records)


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.fixture_root = Path(cls.fixture.name)
        cls.trusted = {"harness/gpu_gen.py": "1" * 64, "harness/hf_run.py": "2" * 64,
                       "harness/evaluation_integrity.py": "3" * 64, "tasks/VALUE_AMEND_18.json": "4" * 64,
                       "harness/value_stack.py": "7" * 64}
        cls.problems = {
            "math": [{"index": i, "problem": f"Problem {i}", "gold": "a", "level": 1,
                      "subject": "Algebra", "data_sha256": "5" * 64} for i in range(500)],
            "gsm8k": [{"index": i, "question": f"Question {i}", "gold": 1.0, "data_sha256": "6" * 64}
                       for i in H.expected_indices("gsm8k", H.COHORTS[0][1])]}
        cls.provider = {"structuredContent": {"outcome": {"inspections": []}}}
        for cohort_number, (bench, repo, count, dtype) in enumerate(H.COHORTS):
            d = cls.fixture_root / str(cohort_number)
            d.mkdir()
            files = H.names(bench, repo)
            inp = dict(repo=repo, dtype=dtype, commit="a" * 40, weights_sha256={"model.safetensors": "b" * 64},
                       device="NVIDIA A100-SXM4-80GB", torch="2.15.0+cu132", batched=True, amendment="VALUE_AMEND_18")
            reward_inputs = dict(repo=H.PRM_REPO, dtype="float32", commit="c" * 40, weights_sha256="d" * 64,
                                 device=inp["device"], torch=inp["torch"], batched=True, batch=32, chunk=32, bos="<|im_start|>")
            selected = cls.problems[bench][:count]
            ids = [p["index"] for p in selected]
            recipe = dict(version="prlm-gpu-chunks-v1", model_inputs=inp, bench=bench,
                          problem_sha256=H.digest(selected), ids=ids, batch=64, chunk=32,
                          max_batch_positions=65536, source_sha256=cls.trusted["harness/gpu_gen.py"],
                          harness_sha256={Path(p).name: v for p, v in cls.trusted.items() if p.startswith("harness/")},
                          partial=False, planned_problems=count)
            receipt = dict(source_sha=H.SOURCE_PIN, source_files=cls.trusted, production=True,
                           scope_complete=True, campaign_complete=False, complete=False, exit_code=0,
                           arguments=dict(source_sha=H.SOURCE_PIN, model=repo, bench=bench, batch=64, limit=None),
                           elapsed_seconds=10.0, device=inp["device"], gpu_memory_bytes=80000000000,
                           packages=H.PACKAGES, cuda="13.2")
            rows = {p: [] for p in H.PHASES}
            for offset, problem in enumerate(selected):
                i = problem["index"]
                conf = {name: 1.0 for name in H.CONFIDENCE_FIELDS}
                conf["tokens"] = 1
                base = dict(index=i, repo=repo, inputs=inp, gold=problem["gold"], data_sha256=problem["data_sha256"],
                            methods={}, conf={}, amendment="VALUE_AMEND_15" if bench == "math" else "VALUE_AMEND_12")
                if bench == "math":
                    base.update(level=problem["level"], subject=problem["subject"])
                if offset < 3:
                    base.update(replay_identical={"cot": True, "pal": True}, replay_alone_identical={"cot": True, "pal": True})
                for name, n in (("cot-greedy", 1), ("pal-greedy", 1), ("cot-8", 8), ("pal-8", 8)):
                    base["methods"][name] = dict(paths=[[10, 151643] for _ in range(n)], answers=["a"] * n)
                    base["conf"][name] = [dict(conf) for _ in range(n)]
                common = dict(index=i, repo=repo, inputs=inp, bench=bench)
                verify = dict(common, amendment="VALUE_AMEND_16", clusters=["a"], next_index=ids[(offset + 1) % count], next_clusters=["a"],
                              checkers=[dict(tokens=2, program="def check(answer): pass", results=[None], shuffled=[None]) for _ in range(8)],
                              csv=[dict(tokens=2, program="def verify(): pass", result=None) for _ in range(8)])
                extra = dict(common, amendment="VALUE_AMEND_17", extra=dict(paths=[[10, 151643] for _ in range(8)], answers=["a"] * 8),
                             conf_extra=[dict(conf) for _ in range(8)], texts16=["trace"] * 16)
                reward = {k: v for k, v in extra.items() if k != "texts16"}
                reward.update(prm_inputs=reward_inputs, reward_source_sha256=H.digest(extra),
                              prm16=[0.5] * 16, prm16_steps=[[0.5] for _ in range(16)], prm16_input_tokens=[3] * 16)
                for phase, row in zip(H.PHASES, (base, verify, extra, reward)):
                    rows[phase].append(row)
            for phase, value in rows.items():
                write(d / files[phase], value)
            write(d / files["manifest"], recipe)
            write(d / files["receipt"], receipt)
            checkpoint_records(d, bench, repo)
            job = dict(id=f"job-{cohort_number}", status={"stage": "COMPLETED"}, owner={"name": "clpi"},
                       flavor="a100-large", command=["uv", "run", "hf_run.py", H.SOURCE_PIN, "--model", repo,
                                                     "--bench", bench, "--batch", "64"])
            cls.provider["structuredContent"]["outcome"]["inspections"].append({"job": job})

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dirs = [self.root / str(i) for i in range(4)]
        for i, d in enumerate(self.dirs):
            shutil.copytree(self.fixture_root / str(i), d)
        self.sources = patch.object(H, "trusted_source_files", return_value=self.trusted)
        self.datasets = patch.object(H, "load_problem_inputs", return_value=(self.problems, {"fixture": True}))
        self.sources.start()
        self.datasets.start()

    def tearDown(self):
        self.sources.stop()
        self.datasets.stop()
        self.temp.cleanup()

    def collect(self, **kwargs):
        return H.validate_campaign(self.dirs, provider=kwargs.pop("provider", self.provider), **kwargs)

    def stamp_retained(self, number):
        directory = self.dirs[number]
        receipt = H._json(self.file("receipt", number))
        names = [p.name for p in directory.iterdir() if p.is_file() and p.name not in ("JOB_RECEIPT.json", "ARTIFACT_MANIFEST.json")]
        names += [p.relative_to(directory).as_posix() for p in (directory / "attempts").glob("*.json")]
        manifest = dict(schema="prlm.hf.retained.v1", source_sha=receipt["source_sha"], attempt_id=receipt["attempt_id"],
                        files={name: dict(sha256=H.file_digest(directory / name), bytes=(directory / name).stat().st_size) for name in names})
        manifest["manifest_sha256"] = H.digest(manifest)
        write(directory / "ARTIFACT_MANIFEST.json", manifest)
        receipt["retained_manifest_sha256"] = manifest["manifest_sha256"]
        write(self.file("receipt", number), receipt)

    def persistent_fixture(self):
        provider = copy.deepcopy(self.provider)
        for number, cohort in enumerate(H.COHORTS):
            receipt = H._json(self.file("receipt", number))
            label = f"cohort-{number}-first"
            receipt.update(schema="prlm.hf.job.v2", source_profile=H.PERSISTENT_PROFILE, source_sha="f" * 40,
                           attempt_id=label, prior_attempts=[], mount_required=True, mount_observed=True,
                           durability_guaranteed=False, export_mode="mounted")
            receipt["arguments"].update(source_sha="f" * 40, attempt_id=label, resume=False,
                                         output_dir="/output", require_mounted_output=True, export_mode="mounted")
            write(self.file("receipt", number), receipt)
            job = provider["structuredContent"]["outcome"]["inspections"][number]["job"]
            job["command"] = ["f" * 40 if x == H.SOURCE_PIN else x for x in job["command"]]
            job["command"] += ["--attempt-id", label, "--output-dir", "/output", "--require-mounted-output", "--export-mode", "mounted"]
            checkpoint_records(self.dirs[number], *cohort[:2], persistent=True)
            self.stamp_retained(number)
        return provider

    def persistent_report(self, provider):
        return self.collect(provider=provider, source_pin="f" * 40, profile=H.PERSISTENT_PROFILE)

    def test_explicit_new_profile_collects_and_imports_with_new_reward_keys(self):
        provider = self.persistent_fixture()
        report = self.persistent_report(provider)
        self.assertTrue(report["complete"], report["errors"])
        self.assertEqual(report["source_profile"], H.PERSISTENT_PROFILE)
        H.import_verified(report, self.dirs, self.root / "imported")
        self.assertEqual(len(list((self.root / "imported").rglob("ARTIFACT_MANIFEST.json"))), 4)
        self.assertFalse(self.collect(provider=provider)["complete"])

    def test_verified_checkpoint_frame_profile_does_not_require_bucket_credentials(self):
        provider = self.persistent_fixture()
        for number in range(4):
            receipt = H._json(self.file("receipt", number))
            receipt.update(mount_required=False, mount_observed=False, transport_mode="checkpoint_frames", export_mode="checkpoints")
            receipt["arguments"].update(require_mounted_output=False, output_dir=None, export_mode="checkpoints")
            write(self.file("receipt", number), receipt)
            job = provider["structuredContent"]["outcome"]["inspections"][number]["job"]
            job["command"] = ["checkpoints" if x == "mounted" else x for x in job["command"] if x not in ("--require-mounted-output", "--output-dir", "/output")]
        report = self.persistent_report(provider)
        self.assertTrue(report["complete"], report["errors"])

    def test_legacy_reward_checkpoint_key_cannot_pass_new_profile(self):
        provider = self.persistent_fixture()
        checkpoint_records(self.dirs[0], *H.COHORTS[0][:2], persistent=False)
        self.stamp_retained(0)
        report = self.persistent_report(provider)
        self.assertFalse(report["complete"])
        self.assertIn("checkpoint identities", " ".join(report["errors"]))

    def test_mounted_retrieval_checks_exact_bytes_independently(self):
        provider = self.persistent_fixture()
        with self.file("extra").open("a") as stream:
            stream.write("\n")               # same parsed rows, different retained bytes
        report = self.persistent_report(provider)
        self.assertFalse(report["complete"])
        self.assertIn("retrieved bytes", " ".join(report["errors"]))

    def test_resumed_campaign_requires_prior_receipt_and_terminal_provider(self):
        provider = self.persistent_fixture()
        receipt = H._json(self.file("receipt"))
        previous = copy.deepcopy(receipt)
        previous.update(attempt_id="prior", scope_complete=False, exit_code=124, timeout=True)
        previous["arguments"]["attempt_id"] = "prior"
        path = self.dirs[0] / "attempts/prior.json"
        path.parent.mkdir()
        write(path, previous)
        receipt["prior_attempts"] = [dict(attempt_id="prior", receipt="attempts/prior.json", sha256=H.file_digest(path))]
        receipt["arguments"]["resume"] = True
        write(self.file("receipt"), receipt)
        jobs = provider["structuredContent"]["outcome"]["inspections"]
        old_job = copy.deepcopy(jobs[0]["job"])
        old_job.update(id="earlier-attempt", status={"stage": "CANCELED"})
        old_job["command"] = ["prior" if x == receipt["attempt_id"] else x for x in old_job["command"]]
        jobs[0]["job"]["command"].append("--resume")
        jobs.append({"job": old_job})
        self.stamp_retained(0)
        report = self.persistent_report(provider)
        self.assertTrue(report["complete"], report["errors"])
        cohort = report["cohorts"][H.cohort_key(*H.COHORTS[0][:2])]
        self.assertEqual(len(cohort["provider_attempts"]), 2)
        H.import_verified(report, self.dirs, self.root / "imported")
        self.assertEqual(len(list((self.root / "imported").rglob("prior.json"))), 1)
        old_job["status"]["stage"] = "RUNNING"
        self.assertFalse(self.persistent_report(provider)["complete"])
        jobs.pop()
        self.assertFalse(self.persistent_report(provider)["complete"])
        path.write_text("tampered")
        self.assertIn("receipt missing or digest mismatch", " ".join(self.persistent_report(provider)["errors"]))

    def test_source_profiles_require_explicit_immutable_pairing(self):
        for source, profile in ((H.SOURCE_PIN, H.PERSISTENT_PROFILE), ("f" * 40, H.LEGACY_PROFILE), ("main", H.PERSISTENT_PROFILE)):
            report = self.collect(source_pin=source, profile=profile)
            self.assertFalse(report["complete"])
            self.assertIn("trusted input validation unavailable", " ".join(report["errors"]))

    def file(self, phase, cohort=0):
        return self.dirs[cohort] / H.names(*H.COHORTS[cohort][:2])[phase]

    def test_complete_campaign_import_and_cost_scope(self):
        report = self.collect()
        self.assertTrue(report["complete"], report["errors"])
        self.assertTrue(report["control_passed"])
        self.assertFalse(report["scientific_claims_established"])
        cohort = report["cohorts"][H.cohort_key(*H.COHORTS[0][:2])]
        self.assertEqual(cohort["cost"]["base_generated_tokens"], 400 * 18 * 2)
        self.assertEqual(cohort["cost"]["reward_input_tokens"], 400 * 16 * 3)
        self.assertIsNone(cohort["cost"]["total_compute"])
        self.assertIsNone(cohort["cost"]["actual_billing_usd"])
        H.import_verified(report, self.dirs, self.root / "imported")
        self.assertEqual(len(list((self.root / "imported").glob("*.jsonl"))), 16)
        self.assertEqual(H._json(self.root / "imported" / "CAMPAIGN.json"), report)
        self.assertEqual(len(list((self.root / "imported" / "receipts").rglob("JOB_RECEIPT.json"))), 4)

    def test_missing_phase_never_imports_partial(self):
        self.file("stack").unlink()
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertIn("missing/unsafe stack-", " ".join(report["errors"]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            H.import_verified(report, self.dirs, self.root / "imported")

    def test_missing_problem_and_conflicting_duplicates_fail(self):
        rows = H._rows(self.file("base"))
        write(self.file("base"), rows[:-1])
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertIn("phase rows", " ".join(report["errors"]))
        rows.append(dict(rows[-1], gold="conflict"))
        write(self.file("base"), rows)
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertIn("phase rows", " ".join(report["errors"]))

    def test_cpu_crossmix_rejected_even_with_same_row_ids(self):
        rows = H._rows(self.file("base"))
        rows[0]["inputs"]["device"] = "cpu"
        rows[0]["inputs"]["batched"] = False
        write(self.file("base"), rows)
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertTrue(any("phase rows" in e or "provenance" in e for e in report["errors"]))

    def test_checkpoint_content_tamper_rejected(self):
        rows = H._rows(self.file("base"))
        rows[0]["methods"]["cot-8"]["answers"][0] = "modified"
        write(self.file("base"), rows)
        report = self.collect()
        self.assertFalse(report["complete"])
        self.assertIn("checkpoint identities", " ".join(report["errors"]))

    def test_checkpoint_input_tamper_rejected(self):
        checkpoint = H._json(self.file("checkpoints"))
        next(iter(checkpoint.values()))["input_sha256"] = "f" * 64
        write(self.file("checkpoints"), checkpoint)
        self.assertIn("checkpoint identities", " ".join(self.collect()["errors"]))

    def test_source_pin_and_blob_map_both_checked(self):
        original = H._json(self.file("receipt"))
        for change in (dict(source_sha="f" * 40), dict(source_files={})):
            write(self.file("receipt"), dict(original, **change))
            report = self.collect()
            self.assertFalse(report["complete"])
            self.assertIn("source", " ".join(report["errors"]))

    def test_reward_metadata_source_tokens_and_nonfinite_rejected(self):
        original = H._rows(self.file("stack"))
        mutations = [lambda r: r.pop("prm_inputs"),
                     lambda r: r.update(reward_source_sha256="f" * 64),
                     lambda r: r.update(prm16_input_tokens=[-1] * 16),
                     lambda r: r.update(prm16=[float("nan")] * 16),
                     lambda r: r.update(prm16_steps=[[float("inf")]] * 16)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                rows = copy.deepcopy(original)
                mutate(rows[0])
                write(self.file("stack"), rows)
                report = self.collect()
                self.assertFalse(report["complete"])
                self.assertTrue(report["errors"])

    def test_provider_final_state_is_independent_of_receipt_exit(self):
        provider = copy.deepcopy(self.provider)
        provider["structuredContent"]["outcome"]["inspections"][0]["job"]["status"]["stage"] = "ERROR"
        self.assertFalse(self.collect(provider=provider)["complete"])
        self.assertFalse(self.collect(provider=None)["complete"])

    def test_failed_control_is_retained_as_generation_not_promoted_to_pass(self):
        rows = H._rows(self.file("base"))
        rows[0]["replay_identical"]["cot"] = False
        rows[0]["conf"]["pal-greedy"][0]["argmax_rate"] = 0.5
        write(self.file("base"), rows)
        checkpoint_records(self.dirs[0], *H.COHORTS[0][:2])
        report = self.collect()
        self.assertTrue(report["complete"], report["errors"])
        self.assertFalse(report["control_passed"])
        controls = report["cohorts"][H.cohort_key(*H.COHORTS[0][:2])]["controls"]
        self.assertEqual(controls["replay_identical"]["status"], "failed")
        self.assertEqual(controls["greedy_argmax"]["status"], "failed")

    def test_problem_hash_is_independently_reconstructed(self):
        recipe = H._json(self.file("manifest"))
        recipe["problem_sha256"] = "f" * 64
        write(self.file("manifest"), recipe)
        self.assertIn("trusted dataset", " ".join(self.collect()["errors"]))

    def test_import_rechecks_bytes_and_does_not_leave_partial_output(self):
        report = self.collect()
        with self.file("base").open("a") as stream:
            stream.write("\n")
        destination = self.root / "imported"
        with self.assertRaisesRegex(ValueError, "changed after validation"):
            H.import_verified(report, self.dirs, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".campaign-*")), [])

    def test_a_rehashed_complete_flag_is_not_a_valid_import_proof(self):
        report = self.collect()
        report["cohorts"] = {}
        report["manifest_sha256"] = H.digest({k: v for k, v in report.items() if k != "manifest_sha256"})
        with self.assertRaisesRegex(ValueError, "report does not follow"):
            H.import_verified(report, self.dirs, self.root / "imported")
        self.assertFalse((self.root / "imported").exists())

    def test_partial_receipt_and_duplicate_directory_rejected(self):
        receipt = H._json(self.file("receipt"))
        receipt.update(production=False, scope_complete=False)
        write(self.file("receipt"), receipt)
        self.assertFalse(self.collect()["complete"])
        report = H.validate_campaign(self.dirs + [self.dirs[0]], provider=self.provider)
        self.assertIn("duplicate/conflicting", " ".join(report["errors"]))

    def interrupted_base(self, retained=64):
        rows = H._rows(self.file("base"))
        write(self.file("base"), rows[:retained])
        for phase in ("verify", "extra", "stack"):
            self.file(phase).unlink()
        identities = H._json(self.file("checkpoints"))
        kept = {name: value for name, value in identities.items()
                if "/base-" in name and int(Path(name).stem.split("-")[-1]) < retained}
        write(self.file("checkpoints"), kept)
        receipt = H._json(self.file("receipt"))
        receipt.update(exit_code=124, timeout=True, scope_complete=False)
        write(self.file("receipt"), receipt)
        return kept

    def test_hydrate_interrupted_prefix_reuses_original_checkpoint_contract(self):
        original = self.interrupted_base()
        source_hash = H.file_digest(self.file("base"))
        dest = self.root / "hydrated"
        report = H.hydrate_checkpoints(self.dirs[0], dest)
        self.assertTrue(report["resume_ready"])
        self.assertFalse(report["campaign_complete"])
        self.assertEqual(report["retained_rows"], {"base": 64, "verify": 0, "extra": 0, "stack": 0})
        self.assertEqual(H.file_digest(self.file("base")), source_hash)
        self.assertFalse((self.dirs[0] / "checkpoints").exists())
        for name, old in original.items():
            hydrated = H._json(dest / name)
            self.assertEqual(hydrated["input_sha256"], old["input_sha256"])
            self.assertEqual(H.digest(hydrated["rows"]), old["row_sha256"])
            self.assertEqual([r["index"] for r in hydrated["rows"]], old["ids"])
        from gpu_gen import checkpointed
        recipe = H._json(self.file("manifest"))
        name = next(name for name in original if name.endswith("base-0.json"))
        def should_not_generate():
            raise AssertionError("valid hydrated checkpoint was recomputed")
        rows = checkpointed(str(dest / name), {"recipe": recipe, "stage": "base", "start": 0},
                            recipe["ids"][:32], should_not_generate)
        self.assertEqual(len(rows), 32)

    def test_hydration_refuses_missing_rows_and_changed_input_hash(self):
        self.interrupted_base()
        rows = H._rows(self.file("base"))
        write(self.file("base"), rows[:-1])
        with self.assertRaisesRegex(ValueError, "checkpoint row"):
            H.hydrate_checkpoints(self.dirs[0], self.root / "hydrated")
        write(self.file("base"), rows)
        identities = H._json(self.file("checkpoints"))
        next(iter(identities.values()))["input_sha256"] = "f" * 64
        write(self.file("checkpoints"), identities)
        with self.assertRaisesRegex(ValueError, "checkpoint identities"):
            H.hydrate_checkpoints(self.dirs[0], self.root / "hydrated")
        self.assertFalse((self.root / "hydrated").exists())

    def test_hydration_reward_prefix_uses_original_three_field_input_recipe(self):
        cohort = 3
        stack = H._rows(self.file("stack", cohort))
        write(self.file("stack", cohort), stack[:32])
        identities = H._json(self.file("checkpoints", cohort))
        identities = {name: value for name, value in identities.items()
                      if "/reward-" not in name or name.endswith("reward-0.json")}
        write(self.file("checkpoints", cohort), identities)
        dest = self.root / "hydrated"
        report = H.hydrate_checkpoints(self.dirs[cohort], dest)
        self.assertEqual(report["retained_rows"]["stack"], 32)
        name = next(name for name in identities if "/reward-" in name)
        saved = H._json(dest / name)
        extra = H._rows(self.file("extra", cohort))[:32]
        recipe = H._json(self.file("manifest", cohort))
        expected = dict(source=H.digest(extra), reward=stack[0]["prm_inputs"], code=recipe["source_sha256"])
        self.assertEqual(saved["input_sha256"], H.digest(expected))


if __name__ == "__main__":
    unittest.main()
