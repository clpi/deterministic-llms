"""Regression and leakage controls on the real retained selective receipts."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pareto_math as M
import pareto_policy as P

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'out/value/math-primary-cpu-selective'
METADATA=ROOT/'out/value/math-primary-cpu/math-Qwen_Qwen3-1.7B-Base.jsonl.gz'


class ReplayTests(unittest.TestCase):
    def modified_source(self, directory, change):
        directory.mkdir()
        (directory/'CONTRACT.json').write_bytes((SOURCE/'CONTRACT.json').read_bytes())
        with gzip.open(SOURCE/'decisions.jsonl.gz','rt') as stream:
            records=[json.loads(line) for line in stream]
        change(records)
        with gzip.open(directory/'decisions.jsonl.gz','wt') as stream:
            for row in records: stream.write(json.dumps(row)+'\n')
        P._write(directory/'SHA256SUMS.json',{name:P.file_digest(directory/name) for name in ('CONTRACT.json','decisions.jsonl.gz')})

    def test_selection_is_saved_before_eval_and_independent_audit_recounts(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            original=M.split_receipts
            calls=[]
            def guarded(source,contract,split):
                calls.append(split)
                if split=='evaluation':
                    self.assertTrue((path/'SELECTION.json').is_file())
                    self.assertFalse(json.loads((path/'SELECTION.json').read_text())['evaluation_outcomes_read'])
                return original(source,contract,split)
            with patch.object(M,'split_receipts',side_effect=guarded):
                report=M.replay(SOURCE,METADATA,path)
            self.assertEqual(calls,['calibration','evaluation'])
            self.assertEqual((report['domain_configurations'],report['frontier_vectors'],report['expanded_pairs']),(893871739,150,6289))
            self.assertEqual(report['scores']['evaluation']['route']['correct'],39)
            with patch.object(M,'measure',side_effect=AssertionError),patch.object(M,'score_route',side_effect=AssertionError),patch.object(M,'split_receipts',side_effect=AssertionError),patch.object(P,'choose',side_effect=AssertionError),patch.object(P,'solve',side_effect=AssertionError):
                self.assertTrue(M.audit(path,SOURCE,METADATA)['verified'])

    def test_eval_outcome_changes_cannot_select_a_different_route(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            altered=root/'source'
            def change(records):
                for row in records:
                    if row['split']=='evaluation' and type(row['correct']) is bool:
                        row['correct']=not row['correct']
            self.modified_source(altered,change)
            a=M.replay(SOURCE,METADATA,root/'a')
            b=M.replay(altered,METADATA,root/'b')
            self.assertEqual(a['selected_route'],b['selected_route'])
            self.assertEqual(a['selected_global_policy'],b['selected_global_policy'])
            self.assertEqual(a['scores']['calibration'],b['scores']['calibration'])
            self.assertNotEqual(a['scores']['evaluation'],b['scores']['evaluation'])

    def test_missing_family_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.modified_source(root/'source',lambda rows:rows.pop(0))
            with self.assertRaises(ValueError):
                M.replay(root/'source',METADATA,root/'out')
            self.assertFalse((root/'out'/'SELECTION.json').exists())

    def test_infeasible_query_does_not_claim_a_constraint_satisfying_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            report=M.replay(SOURCE,METADATA,path,0)
            selection=json.loads((path/'SELECTION.json').read_text())
            for name in ('route_choice','global_choice'):
                self.assertFalse(selection[name]['feasible'])
                self.assertFalse(selection[name]['finite_domain_optimum_established'])
                self.assertIsNone(selection[name]['selected'])
            self.assertEqual(report['scores']['evaluation']['route']['accepted'],0)
            self.assertIsNone(report['scores']['evaluation']['route']['conditional_risk'])

    def test_tampered_finite_count_is_rejected_even_with_valid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            M.replay(SOURCE,METADATA,path)
            report=json.loads((path/'REPORT.json').read_text())
            report['domain_configurations']+=1
            P._write(path/'REPORT.json',report)
            with self.assertRaisesRegex(ValueError,'finite search counts'):
                M.audit(path,SOURCE,METADATA)


if __name__=='__main__':
    unittest.main()
