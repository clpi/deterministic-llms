import copy
import itertools
import random
import sys
import unittest
from fractions import Fraction

import context_compiler as C
import incremental_policy as P
import incremental_runtime as R


def merged_encoder(text):
    # Nonadditive across item and frame boundaries: the pair 'ab' is one token.
    result, i = [], 0
    while i < len(text):
        if text[i:i + 2] == 'ab':
            result.append(1000)
            i += 2
        else:
            result.append(ord(text[i]))
            i += 1
    return result


class ContextTests(unittest.TestCase):
    def make(self, facts=None, encode=None, namespace='context'):
        reg = C.install(R.Registry())
        tok = C.register_tokenizer(reg, 'fixture-tokenizer', '1', encode or merged_encoder)
        runtime = R.Runtime(facts or {}, {}, reg, scope='context-test')
        compiler = C.Compiler(runtime, namespace)
        return runtime, compiler, tok

    def configure(self, compiler, tok, *, items=None, space=None, window=100, reserve=4,
                  required=('question',), frame=None, preference=None):
        if items is None:
            items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                     'full': C.item('abcdef', {'benefit': 5}),
                     'short': C.item('ab', {'benefit': 2})}
        if space is None:
            space = C.layout_space({'0-question': [['q']], '1-variant': [[], ['full'], ['short']]})
        compiler.configure(space, items, metrics={'benefit': 'max'}, tokenizer=tok,
            model={'model': 'fixture', 'revision': 'v1'}, context_window=window,
            output_reserve=reserve, required=required, frame=frame,
            preference=preference or {'mode': 'lexicographic', 'order': ['benefit', 'tokens']})

    def test_exact_whole_prompt_tokenization_includes_cross_item_merges(self):
        r, c, tok = self.make()
        items = {'q': C.item('a', {'benefit': 0}, covers=['question']),
                 'full': C.item('b', {'benefit': 1})}
        space = P.CandidateSpace({'joined': {'items': ['q', 'full']}}, 1, 0)
        self.configure(c, tok, items=items, space=space, window=2, reserve=1,
                       frame={'prefix': '', 'separator': '', 'suffix': ''})
        cert = c.solve()
        packet = c.packet(cert)
        self.assertEqual(packet['input_ids'], [1000])
        self.assertEqual(packet['prompt'], 'ab')
        self.assertEqual(len(merged_encoder('a')) + len(merged_encoder('b')), 2)
        self.assertTrue(cert['finite_domain_optimum_established'])
        c.audit_cold(cert)

    def test_framing_is_included_in_the_budget(self):
        r, c, tok = self.make()
        self.configure(c, tok, window=4, reserve=1, frame={'prefix': 'HEAD', 'separator': '|', 'suffix': 'TAIL'})
        cert = c.solve()
        self.assertTrue(cert['finite_domain_infeasible_established'])
        self.assertIsNone(cert['selected'])

    def test_required_content_cannot_be_dropped_to_fit(self):
        r, c, tok = self.make()
        items = {'q': C.item('REQUIRED', {'benefit': 0}, covers=['question'])}
        self.configure(c, tok, items=items, space=C.layout_space({'q': [[], ['q']]}), window=3, reserve=2)
        cert = c.solve()
        self.assertTrue(cert['complete'])
        self.assertTrue(cert['finite_domain_infeasible_established'])
        with self.assertRaises(R.ContractError):
            c.packet(cert)

    def test_dependencies_and_exclusions_are_complete_layout_constraints(self):
        r, c, tok = self.make()
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                 'full': C.item('A', {'benefit': 6}, requires=['source']),
                 'source': C.item('S', {'benefit': 1}, excludes=['short']),
                 'short': C.item('B', {'benefit': 3})}
        layouts = P.CandidateSpace({'missing': {'items': ['q', 'full']},
            'conflict': {'items': ['q', 'source', 'short']},
            'valid': {'items': ['q', 'source', 'full']}}, 3, 0)
        self.configure(c, tok, items=items, space=layouts)
        cert = c.solve()
        self.assertEqual(c.packet(cert)['layout'], 'valid')
        self.assertEqual([x['result']['status'] for x in cert['rows']].count('eligible'), 1)

    def test_unknown_permission_prevents_an_exact_optimum(self):
        r, c, tok = self.make()
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                 'full': C.item('secret', {'benefit': 10}, guards=['permission'])}
        self.configure(c, tok, items=items,
                       space=C.layout_space({'q': [['q']], 'x': [[], ['full']]}))
        cert = c.solve()
        self.assertFalse(cert['complete'])
        self.assertEqual(c.packet(cert)['items'], ['q'])
        r.update({'permission': True})
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'full'])

    def test_revocation_blocks_old_packet_and_reuses_tokenization(self):
        r, c, tok = self.make({'permission': True})
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                 'full': C.item('secret', {'benefit': 10}, guards=['permission'])}
        self.configure(c, tok, items=items,
                       space=C.layout_space({'q': [['q']], 'x': [[], ['full']]}))
        old = c.solve()
        before = r.stats['operator_work']['context_tokenizations']
        r.update({'permission': False})
        with self.assertRaises(ValueError):
            c.packet(old)
        new = c.solve()
        self.assertEqual(c.packet(new)['items'], ['q'])
        self.assertEqual(r.stats['operator_work']['context_tokenizations'], before)
        self.assertNotIn('secret', c.packet(new)['prompt'])
        c.audit_cold(new)

    def test_summary_inherits_permission_and_pins_source_content(self):
        source = {'body': 'original long fact'}
        r, c, tok = self.make({'source': source, 'permission': True})
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                 'full': C.item(source['body'], {'benefit': 2}, guards=['permission'],
                                bindings={'source': C.value_digest(source)}),
                 'short': C.item('summary', {'benefit': 3}, inherits=['full'])}
        self.configure(c, tok, items=items)
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'short'])
        r.update({'source': {'body': 'corrected fact'}})
        changed = c.solve()
        self.assertFalse(changed['complete'])
        self.assertEqual(c.packet(changed)['items'], ['q'])
        items['full']['bindings']['source'] = C.value_digest({'body': 'corrected fact'})
        items['full']['text'] = 'corrected fact'
        self.assertEqual(r.demand(c.item_key('short')).value['bindings'],
                         {'source': C.value_digest(source)})
        c.update_item('full', items['full'])
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'full'])
        items['short']['text'] = 'corrected summary'
        items['short']['bindings']['source'] = C.value_digest({'body': 'corrected fact'})
        c.update_item('short', items['short'])
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'short'])
        r.update({'permission': False})
        self.assertEqual(c.packet(c.solve())['items'], ['q'])

    def test_capacity_and_preference_changes_reuse_all_encodings(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        first = c.solve()
        self.assertEqual(c.packet(first)['items'], ['q', 'full'])
        before = r.stats['operator_work']['context_tokenizations']
        c.set_limits(context_window=8)
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'short'])
        c.set_limits(context_window=100)
        c.reweight({'mode': 'lexicographic', 'order': ['tokens', 'benefit']})
        self.assertEqual(c.packet(c.solve())['items'], ['q'])
        self.assertEqual(r.stats['operator_work']['context_tokenizations'], before)

    def test_capped_domain_keeps_omissions_even_without_a_feasible_prefix(self):
        r, c, tok = self.make()
        space = C.layout_space({'q': [[], ['q']]}, max_layouts=1)
        self.configure(c, tok, items={'q': C.item('Q', {'benefit': 1}, covers=['question'])}, space=space)
        cert = c.solve()
        self.assertEqual(cert['unresolved_count'], 1)
        self.assertFalse(cert['complete'])
        self.assertFalse(cert['finite_domain_infeasible_established'])
        self.assertIsNone(cert['selected'])
        self.assertEqual(C.layout_space({'q': [[], ['q']]}, max_layouts=0).unresolved_count, 2)

    def test_demand_cap_is_distinct_from_layout_enumeration_cap(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        cert = c.solve(max_layouts=1)
        self.assertEqual(cert['unresolved_count'], 0)
        self.assertEqual(len(cert['unresolved_ids']), 2)
        self.assertFalse(cert['complete'])

    def test_actual_generation_item_binds_ids_model_mode_and_reservation(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        cert = c.solve()
        class FakeLM:
            inputs = {'model': 'fixture', 'revision': 'v1'}
            encode = staticmethod(merged_encoder)
            def generate(self, *args, **kwargs):
                raise AssertionError('context compiler must not call generation')
        lm = FakeLM()
        ids, mode, seed = c.generation_item(cert, lm, max_new=4)
        self.assertEqual(ids, c.packet(cert)['input_ids'])
        self.assertEqual((mode, seed), ('greedy', None))
        self.assertEqual(c.generation_item(cert, lm, mode='sample', seed=17, max_new=2)[1:], ('sample', 17))
        for kwargs in ({'max_new': 5}, {'max_new': 0}, {'mode': 'sample'}, {'mode': 'greedy', 'seed': 1}):
            with self.assertRaises(R.ContractError):
                c.generation_item(cert, lm, **kwargs)
        lm.inputs = {'model': 'other'}
        with self.assertRaises(R.ContractError):
            c.generation_item(cert, lm)
        lm.inputs = {'model': 'fixture', 'revision': 'v1'}
        lm.encode = lambda text: [42]
        with self.assertRaises(R.ContractError):
            c.generation_item(cert, lm)

    def test_mutation_during_dispatch_encoding_is_refused(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        cert = c.solve()
        class FakeLM:
            inputs = {'model': 'fixture', 'revision': 'v1'}
            def encode(self, text):
                r.update({'concurrent': True})
                return merged_encoder(text)
        with self.assertRaises(ValueError):
            c.generation_item(cert, FakeLM())

    def test_model_identity_mutation_during_encoding_is_refused(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        cert = c.solve()
        class FakeLM:
            inputs = {'model': 'fixture', 'revision': 'v1'}
            def encode(self, text):
                self.inputs = {'model': 'fixture', 'revision': 'changed'}
                return merged_encoder(text)
        with self.assertRaises(R.ContractError):
            c.generation_item(cert, FakeLM())

    def test_selection_root_reconsiders_a_previously_denied_better_candidate(self):
        r, c, tok = self.make({'permission': False})
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                 'full': C.item('useful', {'benefit': 8}, guards=['permission'])}
        self.configure(c, tok, items=items,
                       space=C.layout_space({'q': [['q']], 'x': [[], ['full']]}))
        before = r.demand(c.selection_key)
        self.assertEqual(before.value['status'], 'exact')
        self.assertEqual(before.value['payload']['items'], ['q'])
        r.update({'permission': True})
        after = r.demand(c.selection_key)
        self.assertEqual(after.value['payload']['items'], ['q', 'full'])
        self.assertNotEqual(before.value['selected'], after.value['selected'])
        self.assertEqual(after.value['selected'], c.solve()['selected'])
        r.update({'permission': None})
        self.assertEqual(r.demand(c.selection_key).value['status'], 'partial')

    def test_inherited_guard_remains_after_parent_requalification(self):
        r, c, tok = self.make({'old-permission': True, 'new-permission': True})
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question']),
                 'full': C.item('full', {'benefit': 2}, guards=['old-permission']),
                 'short': C.item('short', {'benefit': 3}, inherits=['full'])}
        self.configure(c, tok, items=items)
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'short'])
        items['full']['guards'] = ['new-permission']
        c.update_item('full', items['full'])
        r.update({'old-permission': False})
        self.assertEqual(c.packet(c.solve())['items'], ['q', 'full'])
        self.assertIn('old-permission', r.demand(c.item_key('short')).value['guards'])

    def test_selection_root_observes_existing_controller_metric_bounds(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        self.assertEqual(r.demand(c.selection_key).value['payload']['items'], ['q', 'full'])
        c.controller.reweight(bounds={'benefit': {'upper': 2}})
        selected = r.demand(c.selection_key).value
        self.assertEqual(selected['payload']['items'], ['q', 'short'])
        self.assertEqual(selected['selected'], c.solve()['selected'])

    def test_packet_does_not_include_the_administrative_snapshot(self):
        r, c, tok = self.make({'unrelated-secret': 'DO NOT EMIT'})
        self.configure(c, tok)
        cert = c.solve()
        self.assertIn('DO NOT EMIT', cert['snapshot_identity'])
        packet = c.packet(cert)
        self.assertNotIn('DO NOT EMIT', R.canonical(packet))
        self.assertNotIn('snapshot_identity', packet)

    def test_equal_value_source_replacement_renews_evidence_without_encoding(self):
        r, c, tok = self.make({'source': 'same'})
        items = {'q': C.item('Q', {'benefit': 1}, covers=['question'], bindings={'source': C.value_digest('same')})}
        self.configure(c, tok, items=items, space=C.layout_space({'q': [['q']]}))
        old = c.solve()
        before = r.stats['operator_work']['context_tokenizations']
        r.update({'source': 'same'})
        new = c.solve()
        self.assertNotEqual(old['snapshot_sha256'], new['snapshot_sha256'])
        with self.assertRaises(ValueError):
            c.packet(old)
        self.assertEqual(c.packet(new)['prompt'], 'Q')
        self.assertEqual(r.stats['operator_work']['context_tokenizations'], before)

    def test_invalid_configuration_is_atomic(self):
        r, c, tok = self.make()
        before = r.snapshot_identity
        for items in ({'q': C.item('Q', {'benefit': 1}, inherits=['missing'])},
                      {'q': C.item('Q', {'benefit': 1}, inherits=['q'])}):
            with self.assertRaises(R.ContractError):
                self.configure(c, tok, items=items, space=C.layout_space({'q': [['q']]}))
            self.assertEqual(r.snapshot_identity, before)
        bad = dict(tok, version='unregistered')
        with self.assertRaises(R.ContractError):
            self.configure(c, bad)
        self.assertEqual(r.snapshot_identity, before)

    def test_encoded_namespaces_are_independent(self):
        r, parent, tok = self.make(namespace='a')
        child = C.Compiler(r, 'a/b')
        self.configure(parent, tok)
        self.configure(child, tok, window=8)
        child_before = child.packet(child.solve())['prompt']
        self.configure(parent, tok, window=7)
        self.assertEqual(child.packet(child.solve())['prompt'], child_before)

    def test_reconfigure_removes_retired_item_and_layout_nodes(self):
        r, c, tok = self.make()
        self.configure(c, tok)
        c.solve()
        self.configure(c, tok, items={'q': C.item('N', {'benefit': 1}, covers=['question'])},
                       space=C.layout_space({'q': [['q']]}))
        self.assertNotIn(c.item_key('full'), r.export()['facts'])
        self.assertNotIn(c.qualify_key('full'), r.export()['definitions'])
        self.assertEqual(c.packet(c.solve())['prompt'], 'N')

    def test_empty_encoded_input_is_ineligible(self):
        r, c, tok = self.make(encode=lambda text: [])
        self.configure(c, tok)
        cert = c.solve()
        self.assertTrue(cert['finite_domain_infeasible_established'])

    def test_independent_oracle_across_100_live_revisions(self):
        rng = random.Random(17291)
        facts = {'g0': True, 'g1': True, 'g2': True}
        r, c, tok = self.make(facts)
        items = {'q': C.item('Q', {'benefit': 0}, covers=['question'])}
        for i in range(3):
            items[str(i)] = C.item('ab' * (i + 1), {'benefit': i + 1}, guards=['g' + str(i)])
        items['2']['requires'] = ['0']
        items['1']['excludes'] = ['2']
        space = C.layout_space({'q': [['q']], 'x0': [[], ['0']], 'x1': [[], ['1']], 'x2': [[], ['2']]})
        window, reserve = 12, 2
        preference = {'mode': 'weighted', 'weights': {'benefit': 1, 'tokens': 1}}
        self.configure(c, tok, items=items, space=space, window=window, reserve=reserve, preference=preference,
                       frame={'prefix': 'a', 'separator': '', 'suffix': 'b'})
        for step in range(100):
            which = rng.randrange(4)
            if which == 0:
                key = 'g' + str(rng.randrange(3))
                facts[key] = rng.choice([True, False, None])
                r.update({key: facts[key]})
            elif which == 1:
                key = str(rng.randrange(3))
                items[key]['text'] = rng.choice(['a', 'b', 'ab', 'aba', 'bba'])
                items[key]['metrics']['benefit'] = rng.randrange(8)
                c.update_item(key, items[key])
            elif which == 2:
                window = rng.randrange(3, 16)
                c.set_limits(context_window=window)
            else:
                preference['weights'] = {'benefit': rng.randrange(4), 'tokens': rng.randrange(4)}
                c.reweight(preference)
            expected, unresolved = {}, False
            # Independent enumeration, encoding arithmetic and dominance; do not
            # call context evaluator, Controller frontier or preference helpers.
            for index, bits in enumerate(itertools.product([False, True], repeat=3)):
                chosen = ['q'] + [str(i) for i, bit in enumerate(bits) if bit]
                bad = any(set(items[k]['requires']) - set(chosen) or set(items[k]['excludes']) & set(chosen) for k in chosen)
                states = [facts[g] for k in chosen for g in items[k]['guards']]
                if bad or any(g is False for g in states):
                    continue
                if any(g is None for g in states):
                    unresolved = True
                    continue
                text = 'a' + ''.join(items[k]['text'] for k in chosen) + 'b'
                # Count nonoverlapping 'ab' directly instead of invoking encoder.
                token_count = len(text) - text.count('ab')
                if token_count + reserve > window:
                    continue
                benefit = sum(items[k]['metrics']['benefit'] for k in chosen)
                expected['layout-' + str(index)] = (-benefit, token_count)
            frontier = {name for name, value in expected.items() if not any(
                all(a <= b for a, b in zip(other, value)) and other != value for other in expected.values())}
            cert = c.solve()
            selection = r.demand(c.selection_key).value
            self.assertEqual(selection['selected'], cert['selected'], step)
            self.assertEqual(selection['complete'], cert['complete'], step)
            self.assertEqual(selection['frontier'], cert['frontier'], step)
            observed = {row['candidate']['layout']: (-row['result']['metrics']['benefit'], row['result']['metrics']['tokens'])
                        for row in cert['rows'] if row['result']['status'] == 'eligible'}
            self.assertEqual(observed, expected, step)
            actual_frontier = {bytes.fromhex(name).decode() for name in cert['frontier']}
            self.assertEqual(actual_frontier, frontier, step)
            self.assertEqual(cert['complete'], not unresolved, step)
            if frontier:
                w = preference['weights']
                selected = min(frontier, key=lambda name: (expected[name][0]*w['benefit'] + expected[name][1]*w['tokens'],
                                                          *expected[name], name.encode().hex()))
                self.assertEqual(c.packet(cert)['layout'], selected, step)
            else:
                self.assertIsNone(cert['selected'])
            if step % 10 == 0:
                c.audit_cold(cert)


if __name__ == '__main__':
    unittest.main()
