"""Adversarial controls restored after the scratch runtime reset."""
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import adaptive_archive as A
import cascade_analysis as C
import hybrid_solver as H
import pareto_policy as P
import selective_policy as S


class ExactComparison:
    def equivalent(self, left, right):
        return left == right


class ExactJudge:
    def __init__(self, labels):
        self.labels = labels
    def correct(self, identity, answer):
        return answer == self.labels[identity]


class Forbidden:
    def __getitem__(self, key):
        raise AssertionError("read forbidden gold or future trace: " + str(key))


class PrefixOnly:
    def __init__(self, first):
        self.first, self.accesses = first, []
    def __getitem__(self, index):
        self.accesses.append(index)
        if index != 0:
            raise AssertionError("future sample read")
        return self.first


def methods(answer, length=100):
    return {side + "-8": {"answers": [answer] * 8, "paths": [[1] * length for _ in range(8)]} for side in ("cot", "pal")}


def fixture():
    metadata = [{"index": i, "unique_id": "q" + str(i), "subject": "A" if i < 2 else "B"} for i in range(4)]
    small = {i: methods("right" if i < 2 else "wrong") for i in range(4)}
    strong = {i: {"answer": "right", "generated_tokens": 1000} for i in range(4)}
    return small, strong, metadata


class CascadeTests(unittest.TestCase):
    def run_fixture(self, path, flip_test=False, max_expansions=None, source_guard=lambda: None):
        small, strong, metadata = fixture()
        seen = []
        def labels(split, indices):
            seen.append(split)
            self.assertTrue((path / A.DESCRIPTOR).is_file())
            if split == "TEST":
                frozen = json.loads((path / "SELECTION.json").read_text())
                self.assertFalse(frozen["TEST_grading_started"])
                self.assertEqual(set(frozen["queries"]), set(C.QUERY_IDS))
            return {i: "wrong" if flip_test and split == "TEST" else "right" for i in indices}
        report = C.analyze(small, strong, metadata, labels, path, provenance={"fixture": True},
                           comparison_factory=ExactComparison, judge_factory=ExactJudge,
                           max_expansions=max_expansions, source_guard=source_guard)
        return report, seen

    def test_early_acceptance_reads_no_future_or_strong_observation(self):
        arrays = [PrefixOnly("right"), PrefixOnly([1] * 100), PrefixOnly("right"), PrefixOnly([1] * 100)]
        small = {"cot-8": {"answers": arrays[0], "paths": arrays[1]}, "pal-8": {"answers": arrays[2], "paths": arrays[3]}}
        policy = next(p for p in H.family() if p.policy_id.startswith("cascade:b1024-v2-"))
        result = C.predict(small, Forbidden(), "q", policy, ExactComparison())
        self.assertEqual((result["decision"]["origin"], result["decision"]["consumed_cost"], result["decision"]["strong_consumed_cost"]), ("small", 200, 0))
        self.assertTrue(all(a.accesses == [0] for a in arrays))
        self.assertEqual([r["reservation"] for r in result["observations"]], [512, 512])

    def test_unused_inventory_and_fixed_reservation_are_lazy(self):
        result = C.predict(Forbidden(), {"answer": "right", "generated_tokens": 7}, "q", H.family()[1])
        self.assertEqual(result["decision"]["consumed_cost"], 7)
        self.assertEqual(result["observations"][0]["reservation"], 8192)
        self.assertEqual(C.predict(Forbidden(), Forbidden(), "q", H.family()[0])["observations"], [])
        policy = H.HybridPolicy("tiny", "small_only", 511, S.Policy("tiny-small", 511))
        self.assertEqual(C.predict(Forbidden(), Forbidden(), "q", policy)["decision"]["consumed_cost"], 0)

    def test_cascade_fallback_charges_both_models(self):
        policy = next(p for p in H.family() if p.policy_id.startswith("cascade:b1024-v2-"))
        result = C.predict(methods(None, 512), {"answer": "right", "generated_tokens": 1777}, "q", policy)
        d = result["decision"]
        self.assertEqual((d["small_consumed_cost"], d["strong_consumed_cost"], d["consumed_cost"]), (1024,1777,2801))
        self.assertEqual(d["origin"], "strong")
        self.assertEqual([r["stage"] for r in result["observations"]], ["small", "small", "strong"])

    def test_malformed_observations_fail_closed(self):
        for row in ({"answer": "a", "generated_tokens": 8193}, {"answer": 1, "generated_tokens": 1},
                    {"answer": "a", "generated_tokens": -1}, {"answer": "a", "generated_tokens": True}):
            with self.assertRaises(ValueError):
                C.predict(Forbidden(), row, "q", H.family()[1])

    def test_prediction_and_grading_order_complete_inventory_and_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report, seen = self.run_fixture(output)
            self.assertEqual(seen, ["DEV", "TEST"])
            self.assertTrue(report["analysis_complete"])
            self.assertEqual(report["domain_configurations"], 38**2)
            self.assertEqual(A.verify(output)["records"], 4*38)
            self.assertEqual(report["designation"], "NONPRIMARY_DIAGNOSTIC")
            table = report["full_family_TEST_selection_prohibited"]
            self.assertEqual(set(table), {"DEV", "TEST"})
            self.assertTrue(all(len(rows) == 38 for rows in table.values()))
            row = report["queries"][C.QUERY_IDS[0]]["TEST"]["route"]
            self.assertEqual((row["correct"], row["generated_tokens"], row["small_model_tokens"], row["strong_model_tokens"]), (2,1200,200,1000))
            audited = C.audit(output)
            self.assertTrue(audited["verified"])
            self.assertEqual(audited["decision_records"], 152)
            self.assertEqual(audited["finite_metric_options_recounted"], 114)

    def test_test_label_perturbation_preserves_predictions_and_choices(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory)/"a", Path(directory)/"b"
            before, _ = self.run_fixture(first)
            after, _ = self.run_fixture(second, flip_test=True)
            for name in ("DOMAIN.json", "CERTIFICATE.json", "GLOBAL_CERTIFICATE.json", "SELECTION.json", A.DESCRIPTOR):
                self.assertEqual((first/name).read_bytes(), (second/name).read_bytes(), name)
            self.assertNotEqual(before["queries"][C.QUERY_IDS[0]]["TEST"]["route"]["correct"], after["queries"][C.QUERY_IDS[0]]["TEST"]["route"]["correct"])

    def test_partial_search_never_reads_test_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            report, seen = self.run_fixture(path, max_expansions=38)
            self.assertEqual(seen, ["DEV"])
            self.assertFalse(report["analysis_complete"])
            self.assertIsNone(report["frontier_vectors"])
            self.assertEqual(report["unresolved_groups"], ["B"])
            self.assertFalse(C.audit(path)["analysis_complete"])
            certificate = json.loads((path/"CERTIFICATE.json").read_text())
            with self.assertRaises(ValueError):
                P.choose(certificate, C.queries({"generated_tokens": 1, "errors": 0, "abstentions": 0})[C.QUERY_IDS[0]])

    def test_frontier_and_three_choices_match_exhaustive_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.run_fixture(path)
            domain = json.loads((path/"DOMAIN.json").read_text())
            certificate = json.loads((path/"CERTIFICATE.json").read_text())
            selection = json.loads((path/"SELECTION.json").read_text())
            rows = [{"values": [sum(o["values"][i] for o in choice) for i in range(3)], "choices": [o["id"] for o in choice]}
                    for choice in itertools.product(*(g["options"] for g in domain["groups"]))]
            frontier = {tuple(r["values"]) for r in rows if not any(q["values"] != r["values"] and all(a<=b for a,b in zip(q["values"], r["values"])) for q in rows)}
            self.assertEqual(frontier, {tuple(r["values"]) for r in certificate["frontier"]})
            for value in selection["queries"].values():
                query = value["choice"]["query"]
                feasible = [r for r in rows if all(sum(a*b for a,b in zip(b["coefficients"], r["values"])) <= b["maximum"] for b in query["upper_bounds"])]
                order = [C.METRICS.index(m) for m in query["lexicographic_minimize"]]
                expected = min(feasible, key=lambda r: tuple(r["values"][i] for i in order)+tuple(r["choices"])) if feasible else None
                actual = value["choice"]["selected"]
                self.assertEqual(expected, {k:actual[k] for k in ("values", "choices")} if actual else None)

    def test_queries_use_integer_floors_and_coverage_constraints(self):
        q = C.queries({"generated_tokens": 1337, "errors": 12, "abstentions": 3})
        self.assertEqual(q[C.QUERY_IDS[1]]["upper_bounds"][0]["maximum"], 1069)
        self.assertEqual(q[C.QUERY_IDS[2]]["upper_bounds"][0]["maximum"], 1203)
        self.assertEqual(q[C.QUERY_IDS[0]]["upper_bounds"], [{"coefficients":[0,1,0],"maximum":12}, {"coefficients":[0,0,1],"maximum":3}])

    def test_invalid_metadata_and_synthetic_primary_rejected(self):
        small, strong, metadata = fixture()
        for bad in (metadata+[metadata[0]], [{**r,"gold":"x"} for r in metadata], [{**r,"subject":"novel"} if r["index"]==1 else r for r in metadata]):
            with self.assertRaises(ValueError):
                C.population(bad)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "primary designation"):
                C.analyze(small,strong,metadata,Forbidden(),directory,provenance={"primary_sources_validated":True})

    def test_mutated_sources_prevent_report_publication(self):
        calls = []
        def guard():
            calls.append(1)
            if len(calls)>=3:
                raise ValueError("changed source")
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            with self.assertRaisesRegex(ValueError,"changed source"):
                self.run_fixture(path,source_guard=guard)
            self.assertFalse((path/"REPORT.json").exists())

    def test_dataset_git_source_and_rehashed_receipt_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            bad=path/"bad.jsonl"
            bad.write_text('{}\n')
            with self.assertRaisesRegex(ValueError,"dataset pin"):
                C.validate_primary_sources(path,path,bad,bad,"a"*40)
        with patch.object(C.subprocess,"check_output",return_value=b"wrong source"):
            with self.assertRaisesRegex(ValueError,"immutable Git blob"):
                C._git_sources(Path('.'),"a"*40,{"harness/a.py":hashlib.sha256(b"right source").hexdigest()})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            self.run_fixture(path)
            report=json.loads((path/"REPORT.json").read_text())
            report["queries"][C.QUERY_IDS[0]]["TEST"]["route"]["correct"]+=1
            C._write(path/"REPORT.json",report)
            manifest=json.loads((path/"MANIFEST.json").read_text())
            manifest["outputs"]["REPORT.json"]=P.file_digest(path/"REPORT.json")
            C._write(path/"MANIFEST.json",manifest)
            with self.assertRaisesRegex(ValueError,"result or paired count"):
                C.audit(path)

    def test_false_reservation_and_model_charge_rejected(self):
        policy=H.family()[1]
        record=C.predict(Forbidden(),{"answer":"right","generated_tokens":17},"q",policy)
        policies={p.policy_id:p for p in H.family()}
        C.check_decision(record,policies)
        for field,value in (("consumed_cost",16),("small_consumed_cost",1),("policy_sha256","0"*64)):
            bad=deepcopy(record)
            bad["decision"][field]=value
            bad["decision"]["sha256"]=H.digest({k:v for k,v in bad["decision"].items() if k!="sha256"})
            with self.assertRaises(ValueError):
                C.check_decision(bad,policies)
        record["identity"]="q"
        record["observations"][0]["reservation"]=17
        with self.assertRaisesRegex(ValueError,"fixed reservation"):
            C._audit_observations(record,policy)

    def test_primary_loader_rejects_incomplete_cross_model_or_unpinned_runs(self):
        import hf_campaign as F
        import nemotron_eval as N
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            small_dir,strong_dir=root/"small",root/"strong"
            small_dir.mkdir();strong_dir.mkdir()
            data=[{"unique_id":f"q{i}","subject":f"subject{i%7}","problem":"p","answer":"a","level":1} for i in range(500)]
            dataset=root/"data.jsonl";dataset.write_text(''.join(json.dumps(r)+'\n' for r in data))
            dataset_sha=P.file_digest(dataset)
            provider=root/"provider.json";provider.write_text('[]')
            base=small_dir/F.names("math",C.SMALL_MODEL)["base"]
            base.write_text(''.join(json.dumps({"index":i,"inputs":{"commit":"c"*40},"methods":{}})+'\n' for i in range(500)))
            for name in ("RUN.json","PROVENANCE.json","SOURCE.json","EFFECTIVE_CONTRACT.json","RUNTIME.json","MODEL_FILES.json","nemotron.jsonl"):
                (strong_dir/name).write_text('{}\n')
            cohort={"generation_complete":True,"errors":[],"files":{base.name:{"sha256":P.file_digest(base)}}}
            config={"model":{"repo":C.STRONG_MODEL,"revision":C.STRONG_REVISION},"generation":{"max_new_tokens":8192},"dataset":{"sha256":dataset_sha},"effective_sha256":"c"*64}
            run={"phase":"primary","complete":True,"status":"COMPLETED","row_files":{"nemotron.jsonl":P.file_digest(strong_dir/"nemotron.jsonl")}}
            provenance={"source":{"source_sha":"a"*40,"files":{"harness/worker.py":"d"*64}}}
            rows={("greedy",i):{"index":i,"unique_id":f"q{i}"} for i in range(500)}
            expected=set(rows)
            with patch.object(C,"DATA_SHA",dataset_sha), patch.object(F,"trusted_source_files",return_value={}), patch.object(F,"_cohort",return_value=cohort) as small_check, patch.object(N,"validate_run",return_value=(config,run,provenance,expected,rows)) as strong_check, patch.object(C,"_git_sources") as immutable_check:
                small,strong,public,context=C.validate_primary_sources(small_dir,strong_dir,dataset,provider,"a"*40)
                self.assertEqual((len(small),len(strong),len(public)),(500,500,500))
                self.assertTrue(context["primary_sources_validated"])
                immutable_check.assert_called_once()
                cases=[]
                for field,value in (("complete",False),("status","RUNNING"),("phase","smoke")):
                    altered=deepcopy(run);altered[field]=value
                    cases.append((config,altered,provenance,expected,rows))
                for altered in ({**config,"generation":{"max_new_tokens":512}}, {**config,"model":{"repo":C.STRONG_MODEL,"revision":"b"*40}}, {**config,"dataset":{"sha256":"f"*64}}):
                    cases.append((altered,run,provenance,expected,rows))
                cases.append((config,run,provenance,expected,{k:v for k,v in rows.items() if k!=("greedy",499)}))
                bad_rows=deepcopy(rows);bad_rows[("greedy",0)]["unique_id"]="wrong-id"
                cases.append((config,run,provenance,expected,bad_rows))
                cases.append((config,run,{"source":{"source_sha":"b"*40}},expected,rows))
                for returned in cases:
                    strong_check.return_value=returned
                    with self.assertRaises(ValueError):
                        C.validate_primary_sources(small_dir,strong_dir,dataset,provider,"a"*40)
                small_check.return_value={"generation_complete":False,"errors":["missing500"]}
                with self.assertRaisesRegex(ValueError,"hf_campaign"):
                    C.validate_primary_sources(small_dir,strong_dir,dataset,provider,"a"*40)


if __name__ == "__main__":
    unittest.main()
