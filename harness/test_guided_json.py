"""Offline controls for the guided JSON envelope and its provider seam."""
import unittest
from unittest import mock

import executable_relations as ER
import executable_relations_hf as H
import executable_work_provider as P
import guided_json as G

VALID = '{"kind":"relations","nodes":{},"metrics":{"result":[]}}'
ACCEPT = [VALID, VALID + " ", '{"kind":"relations","nodes":{"a":{"n":-1.5e+3,"t":true,"z":null}},"metrics":{}}']
REJECT = ['{"nodes":{},"metrics":{}}', '{"kind":"numeric","nodes":{},"metrics":{}}',
          "```json\n" + VALID + "\n```", VALID + " extra", VALID + "}",
          '{"kind":"relations","nodes":{},"metrics":{},"extra":{}}',
          '{"kind":"relations","nodes":[],"metrics":{}}', '{"kind":"relations","nodes":{}}',
          "", "{", '{"kind":"rel"', '{"kind":"relations" "nodes":{}}']
VOCAB = (b'{', b'}', b'"', b':', b',', b'kind', b'rel', b'ations', b'nodes', b'metrics',
         b'result', b'[]')


class EnvelopeTests(unittest.TestCase):
    def test_schema_is_derived_from_the_public_grammar(self):
        self.assertEqual(G.schema_for({"grammar": ER.PROGRAM_GUIDE}), G.RELATIONS)
        self.assertEqual(G.schema_for({"grammar": {"number": [], "predicate": []}}), G.NUMERIC)

    def test_accepts_only_the_declared_envelope(self):
        for text in ACCEPT:
            self.assertTrue(G.parse_ok(G.RELATIONS, text), text)
        for text in REJECT:
            self.assertFalse(G.parse_ok(G.RELATIONS, text), text)

    def test_mask_admits_only_viable_continuations(self):
        pieces = {index: piece for index, piece in enumerate(VOCAB)}
        constraint = G.Constraint(G.RELATIONS, pieces, eos_ids=(999,))
        self.assertEqual({VOCAB[token] for token in constraint.allowed("")}, {b"{"})
        self.assertEqual({VOCAB[token] for token in constraint.allowed('{"kind":"rel')}, {b'ations'})
        self.assertEqual(constraint.allowed(VALID), [999])
        self.assertEqual(constraint.allowed('{"kind":"numeric"'), [])

    def test_greedy_tokens_under_the_mask_always_reach_a_complete_document(self):
        pieces = {index: piece for index, piece in enumerate(VOCAB)}
        constraint = G.Constraint(G.RELATIONS, pieces, eos_ids=(999,))
        text = ""
        for _ in range(200):
            allowed = constraint.allowed(text)
            self.assertTrue(allowed, "mask reached a dead end at " + text)
            if allowed == [999]:
                break
            text += pieces[allowed[0]].decode()
        self.assertTrue(999 in constraint.allowed(text))
        self.assertTrue(G.parse_ok(G.RELATIONS, text), text)

    def test_digest_binds_id_and_schema(self):
        constraint = G.Constraint(G.RELATIONS, {})
        described = constraint.describe()
        self.assertEqual(described["id"], G.ID)
        self.assertEqual(described["schema"], G.RELATIONS)
        self.assertEqual(described["digest"], constraint.digest)
        self.assertNotEqual(constraint.digest, G.Constraint(G.NUMERIC, {}).digest)


class ProviderSeamTests(unittest.TestCase):
    class LM:
        inputs = {"model": "fixture", "max_context_tokens": 1000}

        def __init__(self):
            self.constraint = None
            self.serial = 0

        def encode(self, text):
            return [1, 2]

        def decode(self, ids):
            return "{}"

        def generate(self, requests, stops, max_new, batch=1):
            return [([3], [])]

    def _observe(self, provider, lm):
        seen = []

        def propose(inner, request):
            seen.append((dict(request), inner._lm.constraint))
            return "observed"

        with mock.patch.object(P.LMProvider, "propose", propose), \
                mock.patch.object(H, "_native_observation", lambda value, *args: value):
            self.assertEqual(provider.propose({"grammar": ER.PROGRAM_GUIDE}), "observed")
        return seen

    def test_constrained_provider_attaches_the_declared_schema_for_one_call(self):
        lm = self.LM()
        provider = H.ProgramProvider(lm, max_new=8, context_window=1000,
                                     frontend="json_constrained",
                                     table=G.trie({1: b"{", 2: b"}"}), eos_ids=(9,))
        seen = self._observe(provider, lm)
        self.assertEqual(len(seen), 1)
        request, constraint = seen[0]
        self.assertEqual(request, {"grammar": ER.PROGRAM_GUIDE})
        self.assertEqual(constraint.schema, G.RELATIONS)
        self.assertEqual(constraint.eos_ids, (9,))
        self.assertIsNone(lm.constraint)

    def test_default_provider_attaches_no_constraint(self):
        lm = self.LM()
        provider = H.ProgramProvider(lm, max_new=8, context_window=1000)
        seen = self._observe(provider, lm)
        self.assertEqual([constraint for _, constraint in seen], [None])
        self.assertIsNone(lm.constraint)


if __name__ == "__main__":
    unittest.main()
