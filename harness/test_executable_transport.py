"""Transport tolerance preserves exact program meaning and original evidence."""
import json
from pathlib import Path
import tempfile
import unittest

import executable_work as W
import executable_work_provider as P
from test_executable_learning import Fixture, contextual_checker
from test_executable_work import Provider, PROGRAM


class TransportTests(unittest.TestCase):
    def test_one_json_envelope_is_accepted_without_searching_or_repairing(self):
        value = {"result": [{"row": {"text": "literal ``` value"}, "weight": 1}]}
        document = json.dumps(value)
        for text in (document, "\n  " + document + " \n", "```json\n" + document + "\n```",
                     "```\n" + document + "\n```"):
            self.assertEqual(W.parse_json_document(text), value)
        for text in ("Here is JSON: " + document, document + " trailing", "```python\n" + document + "\n```",
                     "```json\n" + document, "```json\n" + document + "\n```\n" + document,
                     "```json\n{}\n```\n```json\n{}\n```"):
            with self.assertRaises(ValueError):
                W.parse_json_document(text)

    def test_duplicates_nonfinite_and_size_violations_stay_rejected(self):
        for text in ('{"a":1,"a":2}', '```json\n{"a":1,"a":2}\n```',
                     '{"a":NaN}', '{"a":Infinity}'):
            with self.assertRaises(ValueError):
                W.parse_json_document(text)
        with self.assertRaises(ValueError):
            W.parse_json_document('{"long":true}', max_bytes=5)

    def test_only_explicit_admitted_relational_discriminator_can_be_inferred(self):
        contract = {"inputs": {"rows": "private/source"}, "outputs": ["result"]}
        program = {"nodes": {}, "metrics": {"result": {"input": "rows"}}}
        self.assertEqual(W.parse_program("```json\n" + json.dumps(program) + "\n```", contract, "relations"),
                         {"kind": "relations", **program})
        for kind, altered in ((None, program), ("numeric", program),
                              ("relations", {"kind": "numeric", **program}),
                              ("relations", {**program, "extra": "do not discard"})):
            with self.assertRaises(ValueError):
                W.parse_program(json.dumps(altered), contract, kind)

    def test_raw_observation_is_preserved_and_public_syntax_error_reaches_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory) / "work.sqlite", checker=contextual_checker,
                              parameters={"secret": "PRIVATE_CHECKER_REASON"})
            provider = Provider("not JSON", "```json\n" + json.dumps(PROGRAM) + "\n```")
            result = fixture.work.answer("invoice", provider, max_proposals=2)
            self.assertEqual(result.value["status"], "ready")
            feedback = provider.requests[1]["feedback"][-1]
            self.assertEqual(feedback["kind"], "invalid-program")
            self.assertIn("invalid JSON document", feedback["diagnostic"])
            self.assertEqual(feedback["program"], "not JSON")
            self.assertNotIn("PRIVATE_CHECKER_REASON", json.dumps(provider.requests))
            P._public_request(provider.requests[1])
            active = fixture.journal.checkout("live").export()["facts"][fixture.work.key("active", "invoice")]
            self.assertTrue(active["origin"]["answer"].startswith("```json\n"))
            self.assertEqual(active["program"], PROGRAM)
            self.assertEqual(fixture.resources()["spent"], 6)

    def test_checker_diagnostics_cannot_be_inserted_as_public_syntax_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory) / "work.sqlite")
            provider = Provider("broken")
            fixture.work.answer("invoice", provider)
            request = fixture.work.current("invoice")
            current = fixture.journal.checkout("live").demand(fixture.work.key("request", "invoice")).value
            public = W.public_request(current, "test-dispatch")
            public["feedback"][0]["kind"] = "counterexample"
            with self.assertRaises(ValueError):
                P._public_request(public)


if __name__ == "__main__":
    unittest.main()
