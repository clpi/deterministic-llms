from pathlib import Path
import copy
import tempfile
import unittest
from unittest.mock import patch
import fixed_gsm_baselines as G


class FixedGSMTest(unittest.TestCase):
    def test_predictions_never_grade_and_charge_eos_prefix(self):
        methods,conf={},{}
        for side in ('cot','pal'):
            methods[side+'-8']={'answers':[2.0]*5+[3.0]*3,'paths':[[4,151643,99]]*8}
            methods[side+'-greedy']={'answers':[2.0],'paths':[[4,151643,99]]}
            conf[side+'-8']=[{k:1.0 for k in G.S.CONF11} for _ in range(8)]
        with patch.object(G.V,'same',side_effect=AssertionError('grading in prediction')):
            result=G.predictions(methods,conf)
        self.assertEqual(result['F0'],{'answer':2.0,'solution_tokens':16})
        self.assertEqual(result['F0@16']['solution_tokens'],32)
        self.assertEqual(len(result),15)

    def test_complete_count_does_not_replace_exact_seeded_ids(self):
        repo='Qwen/Qwen3-0.6B-Base';expected=G.E.expected_indices('gsm8k',repo)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'fresh-fixture.jsonl';path.write_text('original')
            validation={'cohorts':{'gsm8k:'+repo:{'generation_complete':True,'errors':[],
                         'files':{path.name:{'sha256':G.B.sha(path)}}}}}
            rows={(repo,i):{} for i in expected}
            with patch.object(G.E,'load_unique',return_value=rows):G.validated(temporary,validation,repo)
            rows.pop((repo,expected[0]));rows[(repo,99999)]={}
            with patch.object(G.E,'load_unique',return_value=rows):
                with self.assertRaises(ValueError):G.validated(temporary,validation,repo)
            path.write_text('changed')
            with self.assertRaises(ValueError):G.validated(temporary,validation,repo)

    def test_incomplete_cohort_and_unbound_input_are_rejected(self):
        repo = 'Qwen/Qwen3-0.6B-Base'
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'fresh-fixture.jsonl'
            path.write_text('original')
            validation = {'cohorts': {'gsm8k:' + repo: {
                'generation_complete': True, 'errors': [],
                'files': {path.name: {'sha256': G.B.sha(path)}}}}}
            rows = {(repo, i): {} for i in G.E.expected_indices('gsm8k', repo)}
            incomplete = copy.deepcopy(validation)
            incomplete['cohorts']['gsm8k:' + repo]['generation_complete'] = False
            with self.assertRaises(ValueError):
                G.validated(temporary, incomplete, repo)
            errors = copy.deepcopy(validation)
            errors['cohorts']['gsm8k:' + repo]['errors'] = ['invalid model provenance']
            with self.assertRaises(ValueError):
                G.validated(temporary, errors, repo)
            (Path(temporary) / 'fresh-unbound.jsonl').write_text('original')
            with patch.object(G.E, 'load_unique', return_value=rows):
                with self.assertRaisesRegex(ValueError, 'unbound'):
                    G.validated(temporary, validation, repo)

    def test_manifest_path_escape_and_symlink_are_rejected(self):
        repo = 'Qwen/Qwen3-0.6B-Base'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / 'raw'
            raw.mkdir()
            outside = root / 'outside.jsonl'
            outside.write_text('original')
            validation = {'cohorts': {'gsm8k:' + repo: {
                'generation_complete': True, 'errors': [],
                'files': {'../outside.jsonl': {'sha256': G.B.sha(outside)}}}}}
            with self.assertRaises(ValueError):
                G.validated(raw, validation, repo)
            link = raw / 'fresh-linked.jsonl'
            link.symlink_to(outside)
            validation['cohorts']['gsm8k:' + repo]['files'] = {
                link.name: {'sha256': G.B.sha(outside)}}
            with self.assertRaises(ValueError):
                G.validated(raw, validation, repo)


if __name__=='__main__':unittest.main()
